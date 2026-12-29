"""Development comparison of three standalone OOS gates."""

import json
from hashlib import sha256
from time import perf_counter_ns

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from customer_support import oos
from customer_support.data.preparation import normalize_input

cal = oos.cal
OUT = oos.OUT.parent / "advanced_oos"
BGE = OUT / "bge"
REV = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
FILES = {
    "model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}
TRAIN = "56d7e275373a685da523dfc632a8c6714011ba6ce830b853a3f08185f1e1ebda"


def session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def encoder():
    from tokenizers import Tokenizer

    if any(cal.sha(BGE / f) != h for f, h in FILES.items()):
        raise ValueError("Invalid BGE package")
    tok = Tokenizer.from_file(str(BGE / "tokenizer.json"))
    tok.enable_truncation(max_length=512)
    tok.enable_padding()
    model = session(BGE / "model.onnx")

    def encode(texts):
        items = tok.encode_batch(texts)
        feeds = {
            name: np.asarray([getattr(i, key) for i in items], dtype=np.int64)
            for name, key in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        }
        hidden = model.run(None, {i.name: feeds[i.name] for i in model.get_inputs()})[0]
        cls = hidden[:, 0, :]
        return cls / np.linalg.norm(cls, axis=1, keepdims=True)

    return encode


def embeddings(rows):
    import onnxruntime as ort
    import tokenizers

    path = cal.DATA.parent / "transformer_train.parquet"
    if cal.sha(path) != TRAIN:
        raise ValueError("Unexpected training fingerprint")
    train = pd.read_parquet(path)
    texts = train.text.map(normalize_input)
    dev = rows.text.map(normalize_input)
    bank = rows.loc[rows.label >= 0]
    if (
        len(train) != 7999
        or set(train.group) & set(bank.group)
        or set(train.row_id) & set(bank.source_id)
        or set(texts.str.casefold()) & set(dev.str.casefold())
        or not texts.equals(train.model_input)
    ):
        raise ValueError("Reference isolation failed")
    encode = encoder()
    result = []
    for name, series, data in [("index", texts, TRAIN), ("queries", dev, oos.HASHES)]:
        meta = dict(
            revision=REV,
            files=FILES,
            data=data,
            normalized_sha256=sha256(json.dumps(series.tolist()).encode()).hexdigest(),
            processing="normalize_input/CLS/L2/512/batch16/no-prefix",
            ort=ort.__version__,
            tokenizers=tokenizers.__version__,
        )
        file = OUT / f"{name}.npy"
        record = file.with_suffix(".json")
        if record.exists():
            if cal.read(record) != dict(meta, sha256=cal.sha(file)):
                raise ValueError("Embedding cache mismatch")
            vectors = np.load(file)
        else:
            batches = []
            for i in range(0, len(series), 16):
                batches.append(encode(series.iloc[i : i + 16].tolist()))
                if i % 800 == 0:
                    print(name, i, flush=True)
            vectors = np.vstack(batches)
            np.save(file, vectors)
            record.write_text(json.dumps(dict(meta, sha256=cal.sha(file)), indent=2))
        if vectors.shape != (len(series), 384) or not np.allclose(
            np.linalg.norm(vectors, axis=1), 1
        ):
            raise ValueError("Invalid embeddings")
        result.append(vectors)
    return result


def energy(logits):
    return -np.logaddexp.reduce(np.asarray(logits, dtype=float), axis=-1)


def similarity(index, query):
    scores = index @ query
    return float(np.partition(scores, -10)[-10:].mean(dtype=float))


def optimal(scores, positive, correct):
    # Rank compression lets the probability sweep handle unbounded in-scope scores.
    unique, ranks = np.unique(scores, return_inverse=True)
    levels = (ranks + 1) / (len(unique) + 1)
    table = oos.sweep(levels, positive, correct).iloc[:-1].copy()
    table["threshold"] = np.r_[unique[0], np.nextafter(unique, np.inf)]
    return dict(oos.select(table), auroc=roc_auc_score(positive, -scores))


def compare(rows, config, temp, index, queries):
    saved = cal.read(oos.OUT / "selection.json")
    path = oos.OUT / "logits.npy"
    if (
        saved["inputs"]
        != dict(
            data=oos.HASHES,
            model=config["sha256"]["model.onnx"],
            config=cal.sha(oos.COMPARISON_CONFIG),
            temperature=cal.sha(oos.TEMPERATURE),
            logits=cal.sha(path),
        )
        or saved["temperature"] != temp
    ):
        raise ValueError("Invalid MSP provenance")
    logits = np.load(path)
    pred = logits.argmax(1)
    correct = pred == rows.label.to_numpy()
    positive = rows.label.to_numpy() < 0
    scores = {
        "MSP": cal.probabilities(logits, temp).max(1),
        "Energy": -energy(logits),
        "kNN": np.array([similarity(index, q) for q in queries]),
    }
    visa = rows.original_intent.eq("international_visa").to_numpy()
    missed = visa & (scores["MSP"] >= saved["threshold"])
    decisions = rows[["source_id", "split", "category", "original_intent"]].copy()
    decisions["prediction"] = pred
    results = {}
    for name, s in scores.items():
        stats = saved["calibrated"] if name == "MSP" else optimal(s, positive, correct)
        accepted = s >= stats["threshold"]
        if (
            accepted[positive].sum() != stats["fn"]
            or accepted[~positive].sum() != stats["tn"]
            or (accepted & correct).sum() / stats["tn"]
            != stats["accepted_intent_accuracy"]
        ):
            raise ValueError("Decision mismatch")
        decisions[name] = s
        decisions[name + "_accepted"] = accepted
        for group in ("distant", "lexical", "adjacent"):
            stats[group] = float((~accepted[rows.category.eq(group).to_numpy()]).mean())
        stats["visa_recovered"] = int((missed & ~accepted).sum())
        stats["visa_accepted"] = int((visa & accepted).sum())
        results[name] = stats
    decisions.to_csv(OUT / "scores.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2))
    print(pd.DataFrame(results).to_string(), flush=True)
    return results


def benchmark(rows, config, temp, index, results):
    from transformers import AutoTokenizer

    folder = cal.PROJECT_ROOT / config["tokenizer_path"]
    if any(cal.sha(folder / f) != h for f, h in config["sha256"].items()):
        raise ValueError("Deployment mismatch")
    tokenizer = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, use_fast=True
    )
    model = session(folder / "model.onnx")
    encode = encoder()
    requests = np.random.default_rng(42).permutation(len(rows))[:330]

    def route(text, name):
        text = normalize_input(text)
        inputs = tokenizer(
            [text], padding=True, truncation=True, max_length=128, return_tensors="np"
        )
        x = model.run(["logits"], dict(inputs))[0].astype(float)
        intent = x.argmax()
        if name == "MSP":
            score = cal.probabilities(x, temp).max()
        elif name == "Energy":
            score = -energy(x)[0]
        else:
            score = similarity(index, encode([text])[0])
        return intent if score >= results[name]["threshold"] else None

    samples = []
    names = list(results)
    for rep in range(3):
        for name in names[rep:] + names[:rep]:
            for j, i in enumerate(requests):
                text = rows.text.iloc[i]
                start = perf_counter_ns()
                route(text, name)
                ms = (perf_counter_ns() - start) / 1e6
                if j >= 30:
                    samples.append((name, rep, int(i), ms))
    frame = pd.DataFrame(samples, columns=["method", "rep", "row", "ms"])
    frame.to_csv(OUT / "latency.csv", index=False)
    table = frame.groupby("method").ms.quantile([0.5, 0.95, 0.99]).unstack()
    table.columns = ["p50", "p95", "p99"]
    table["package_MiB"] = (
        sum((folder / f).stat().st_size for f in config["sha256"]) / 2**20
    )
    table.loc["kNN", "package_MiB"] += (
        sum((BGE / f).stat().st_size for f in FILES) / 2**20
    )
    table["index_MiB"] = 0.0
    table.loc["kNN", "index_MiB"] = (OUT / "index.npy").stat().st_size / 2**20
    table.to_csv(OUT / "benchmark.csv")
    print(table)


def main():
    rows = oos.development()
    config, temp = oos.frozen_settings()
    index, queries = embeddings(rows)
    results = compare(rows, config, temp, index, queries)
    benchmark(rows, config, temp, index, results)

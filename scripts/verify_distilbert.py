"""Reproduce the selected DistilBERT validation report offline on CPU."""

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_info, threadpool_limits
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from customer_support import transformer as ft
from customer_support.baseline import evaluate
from customer_support.data.preparation import normalize_input
from customer_support.diagnostics import confusions

BASE = ft.PROJECT_ROOT / "artifacts/transformer"
SELECTED = BASE / "selected"
OUT = BASE / "verification"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs():
    manifest = read(SELECTED / "fingerprints.json")
    for name, digest in manifest.items():
        path = (SELECTED / name).resolve()
        if not path.is_relative_to(SELECTED.resolve()):
            raise ValueError(name)
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == digest, name
    config = read(SELECTED / "training.json")
    assert config["model"] == ft.MODEL and config["revision"] == ft.REVISION
    assert (
        config["labels"]
        == read(SELECTED / "labels.json")
        == json.loads(json.dumps(ft.label_config()))
    )
    data = ft.PROJECT_ROOT / "data/processed/banking77/transformer_validation.parquet"
    assert hashlib.sha256(data.read_bytes()).hexdigest() == ft.SPLITS["validation"][1]
    rows = pd.read_parquet(data)
    assert len(rows) == 1000 and set(rows.label) == set(range(77))
    assert rows.intent.map(config["labels"]["label2id"]).equals(rows.label)
    assert rows.transformer.eq("validation").all() and rows.text.map(
        normalize_input
    ).equals(rows.model_input)
    return rows


def report(rows, scores):
    rows = rows.assign(prediction=scores.argmax(1))
    names = list(ft.label_config()["label2id"])
    metrics, detail = evaluate(rows.label, rows.prediction, names)
    metrics["loss"] = float(
        (
            np.logaddexp.reduce(scores.astype(float), axis=1)
            - scores[np.arange(len(scores)), rows.label]
        ).mean()
    )
    reference = read(SELECTED / "validation.json")["best"]
    for field, value in metrics.items():
        key = "eval_" + field.lower().replace(" ", "_")
        np.testing.assert_allclose(
            value, reference[key], rtol=0, atol=1e-4 if field == "loss" else 1e-12
        )
    matrix, pairs = confusions(rows, names)
    assert (
        matrix.values.sum() == len(rows)
        and pairs.Total.sum() == rows.label.ne(rows.prediction).sum()
    )
    detail.to_csv(OUT / "per_intent.csv")
    matrix.to_csv(OUT / "confusion_matrix.csv")
    pairs.to_csv(OUT / "confused_pairs.csv", index=False)
    rows[["row_id", "label", "prediction"]].to_csv(OUT / "predictions.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)


def benchmark(rows, predict, path, start, mid, end):
    samples = (
        np.random.default_rng(42)
        .choice(rows.text.tolist(), 500, replace=False)
        .tolist()
    )
    for t in samples[:50]:
        predict([t]).argmax(-1).item()
    times = []
    for rep in range(3):
        for t in samples:
            tick = time.perf_counter_ns()
            predict([t]).argmax(-1).item()
            times.append((time.perf_counter_ns() - tick) / 1e6)
        print(rep, np.percentile(times[-500:], [50, 95, 99]))
    result = dict(
        latency_ms=np.percentile(times, [50, 95, 99]).tolist(),
        weights=(path / "model.safetensors").stat().st_size,
        package=sum(p.stat().st_size for p in path.iterdir()),
        model_ms=(end - mid) * 1000,
        tokenizer_ms=(mid - start) * 1000,
        total_ms=(end - start) * 1000,
        platform=platform.platform(),
        cpu=platform.processor(),
        python=platform.python_version(),
        versions={
            k: version(k)
            for k in ["torch", "transformers", "tokenizers", "numpy", "scikit-learn"]
        },
        threads=[(p["prefix"], p["num_threads"]) for p in threadpool_info()],
    )
    print(result)
    np.savetxt(
        OUT / "requests_ms.csv", np.array(times).reshape(3, 500).T, delimiter=","
    )
    (OUT / "benchmark.json").write_text(json.dumps(result, indent=2))


@torch.inference_mode()
def main(check_reload):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = inputs()
    OUT.mkdir(exist_ok=True)
    path = SELECTED / "best"
    start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    mid = time.perf_counter()
    model, info = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, output_loading_info=True
    )
    model.eval()
    end = time.perf_counter()
    print(info)
    assert (
        not any(info.values())
        and model.config.id2label == ft.label_config()["id2label"]
        and model.config.label2id == ft.label_config()["label2id"]
    )
    assert (
        len(tok) == model.get_input_embeddings().num_embeddings == 30522
        and model.config.num_labels == 77
    )
    assert (
        model.device.type == "cpu"
        and model.dtype == torch.float32
        and not model.training
    )

    def predict(texts):
        batch = tok(
            [normalize_input(t) for t in texts],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        return model(**batch).logits

    def logits():
        return torch.cat(
            [
                predict(rows.text.iloc[i : i + 32].tolist())
                for i in range(0, len(rows), 32)
            ]
        )

    scores = logits()
    assert scores.shape == (1000, 77) and torch.isfinite(scores).all()
    proba = scores.softmax(-1)
    assert torch.isfinite(proba).all() and (proba >= 0).all() and (proba <= 1).all()
    torch.testing.assert_close(proba.sum(-1), torch.ones(1000), atol=1e-6, rtol=0)
    if check_reload:
        np.testing.assert_array_equal(scores.numpy(), np.load(OUT / "logits.npy"))
        print("Independent process reproduced all logits")
    else:
        assert torch.equal(logits(), scores)
        np.save(OUT / "logits.npy", scores.numpy())
        benchmark(rows, predict, path, start, mid, end)
    report(rows, scores.numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-reload", action="store_true")
    with threadpool_limits(limits=1):
        main(parser.parse_args().check_reload)

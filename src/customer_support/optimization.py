"""FP32 DistilBERT export and offline CPU verification."""

import hashlib
import json
import platform
import shutil
import time
from importlib.metadata import version

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from scipy.special import softmax
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from customer_support import transformer as ft
from customer_support.baseline import evaluate
from customer_support.data.preparation import normalize_input

SOURCE = ft.PROJECT_ROOT / "artifacts/transformer/selected"
REFERENCE = SOURCE.parent / "verification"
OUTPUT = ft.PROJECT_ROOT / "artifacts/optimization/onnx-fp32"
PACKAGE = OUTPUT / "inference"
GRAPH = PACKAGE / "model.onnx"
OPSET = 17
MANIFEST = "cebd56f3c69f0458471893b0578b43520c9d68ecf8e2fd0eba52394a06192a03"
LOGITS = "ead763f70de79562921a9a6d379584cb0ac348a8f8be0885584a9fa408e1a3d7"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


def inputs():
    manifest = SOURCE / "fingerprints.json"
    if sha(manifest) != MANIFEST:
        raise ValueError("Unexpected source manifest")
    for name, digest in read(manifest).items():
        if sha(SOURCE / name) != digest:
            raise ValueError(f"Source mismatch: {name}")
    config = read(SOURCE / "training.json")
    labels = json.loads(json.dumps(ft.label_config()))
    if (
        config["revision"] != ft.REVISION
        or config["model"] != ft.MODEL
        or config["max_length"] != 128
        or read(SOURCE / "labels.json") != labels
        or config["labels"] != labels
    ):
        raise ValueError("Unexpected training configuration")
    path = ft.PROJECT_ROOT / "data/processed/banking77/transformer_validation.parquet"
    if (
        sha(path) != ft.SPLITS["validation"][1]
        or sha(REFERENCE / "logits.npy") != LOGITS
    ):
        raise ValueError("Validation or reference fingerprint mismatch")
    rows = pd.read_parquet(path)
    if (
        len(rows) != 1000
        or not rows.transformer.eq("validation").all()
        or not rows.row_id.is_unique
        or not rows.intent.map(labels["label2id"]).equals(rows.label)
        or not rows.text.map(normalize_input).equals(rows.model_input)
    ):
        raise ValueError("Invalid validation inputs")
    return rows


def encode(tokenizer, texts):
    return dict(
        tokenizer(
            [normalize_input(t) for t in texts],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="np",
        )
    )


class Classifier(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def load_model():
    model, info = AutoModelForSequenceClassification.from_pretrained(
        SOURCE / "best", local_files_only=True, output_loading_info=True
    )
    if (
        any(info.values())
        or model.config.id2label != ft.label_config()["id2label"]
        or model.dtype != torch.float32
    ):
        raise ValueError("Unexpected checkpoint")
    return model.cpu().eval()


def export(rows):
    PACKAGE.mkdir(parents=True, exist_ok=True)
    for name in read(SOURCE / "fingerprints.json"):
        if name.startswith("best/") and not name.endswith(".safetensors"):
            shutil.copyfile(SOURCE / name, PACKAGE / (SOURCE / name).name)
    shutil.copyfile(SOURCE / "labels.json", PACKAGE / "labels.json")
    tok = AutoTokenizer.from_pretrained(PACKAGE, local_files_only=True)
    model = load_model()
    batch = encode(tok, rows.text.iloc[:3])
    axes = {0: "batch", 1: "sequence"}
    torch.onnx.export(
        Classifier(model).eval(),
        tuple(torch.from_numpy(batch[k]) for k in ("input_ids", "attention_mask")),
        str(GRAPH),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": axes,
            "attention_mask": axes,
            "logits": {0: "batch"},
        },
        opset_version=OPSET,
        dynamo=False,
        external_data=False,
    )
    onnx.checker.check_model(str(GRAPH), full_check=True)
    graph = onnx.load(GRAPH)
    if graph.opset_import[0].version != OPSET or any(
        i.data_type != onnx.TensorProto.FLOAT for i in graph.graph.initializer
    ):
        raise ValueError("Unexpected opset or parameter type")
    meta = dict(
        opset=OPSET,
        ir=graph.ir_version,
        nodes=len(graph.graph.node),
        initializers=len(graph.graph.initializer),
        source=read(SOURCE / "fingerprints.json")["best/model.safetensors"],
        revision=ft.REVISION,
        manifest=MANIFEST,
        validation=ft.SPLITS["validation"][1],
        max_length=128,
        normalization="NFC, collapse whitespace",
        files={p.name: sha(p) for p in PACKAGE.iterdir()},
    )
    write(OUTPUT / "export.json", meta)
    print(meta, flush=True)


def session(graph=GRAPH):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(graph), sess_options=options, providers=["CPUExecutionProvider"]
    )


def differences(reference, actual):
    if actual.shape != reference.shape or actual.ndim != 2 or actual.shape[1] != 77:
        raise ValueError("Invalid output dimensions")
    for x in (reference, actual):
        if x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Expected finite FP32 logits")
    probs = [softmax(x, axis=1) for x in (reference, actual)]
    for p in probs:
        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise ValueError("Invalid probabilities")
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6, rtol=0)
    stats = {}
    for name, diff in [
        ("logits", abs(actual - reference)),
        ("probabilities", abs(probs[0] - probs[1])),
    ]:
        stats[name] = {
            "max": float(diff.max()),
            "mean": float(diff.mean(dtype=np.float64)),
        }
    return stats


def requests(rows):
    index = np.random.default_rng(42).choice(len(rows), 500, replace=False)
    sample = rows.iloc[index]
    expected = (
        np.random.default_rng(42)
        .choice(rows.text.tolist(), 500, replace=False)
        .tolist()
    )
    if sample.text.tolist() != expected:
        raise ValueError("Request order mismatch")
    return sample


@torch.inference_mode()
def verify(rows, tokenizer, runtime):
    if (
        runtime.get_providers() != ["CPUExecutionProvider"]
        or [x.shape for x in runtime.get_inputs()] != [["batch", "sequence"]] * 2
        or runtime.get_outputs()[0].shape != ["batch", 77]
    ):
        raise ValueError("Unexpected provider or graph dimensions")
    model = load_model()

    def compare_batch(data):
        ref = model(**{k: torch.from_numpy(v) for k, v in data.items()}).logits.numpy()
        pred = runtime.run(["logits"], data)[0]
        return ref, pred

    shapes = []
    for n, length in [(1, 8), (2, 128), (5, 47)]:
        data = dict(
            tokenizer(
                rows.model_input.iloc[:n].tolist(),
                padding="max_length",
                truncation=True,
                max_length=length,
                return_tensors="np",
            )
        )
        ref, pred = compare_batch(data)
        np.testing.assert_allclose(pred, ref, rtol=0, atol=1e-4)
        shapes.append([n, length])
    batches = []
    for i in range(0, len(rows), 32):
        batches.append(compare_batch(encode(tokenizer, rows.text.iloc[i : i + 32])))
    reference, actual = (np.concatenate(x) for x in zip(*batches, strict=True))
    np.testing.assert_array_equal(reference, np.load(REFERENCE / "logits.npy"))
    diff = differences(reference, actual)
    names = list(ft.label_config()["label2id"])
    predictions = reference.argmax(1), actual.argmax(1)
    mismatch = np.flatnonzero(predictions[0] != predictions[1])
    metrics = {
        name: evaluate(rows.label, y, names)[0]
        for name, y in zip(["pytorch", "onnx"], predictions, strict=True)
    }
    np.testing.assert_allclose(
        [metrics["pytorch"][k] for k in ("Accuracy", "Macro F1")],
        [0.923, 0.9237068314077578],
        rtol=0,
        atol=1e-12,
    )
    result = dict(
        shape=list(actual.shape),
        dynamic_checks=shapes,
        differences=diff,
        metrics=metrics,
        disagreements=rows.row_id.iloc[mismatch].tolist(),
        agreement=int(len(rows) - len(mismatch)),
    )
    np.save(OUTPUT / "logits.npy", actual)
    write(OUTPUT / "verification.json", result)
    print(result, flush=True)
    if (
        mismatch.size
        or diff["logits"]["max"] > 1e-4
        or diff["probabilities"]["max"] > 1e-5
    ):
        raise ValueError("Review numerical differences before benchmarking")


def benchmark(rows):
    for name, digest in read(OUTPUT / "export.json")["files"].items():
        if sha(PACKAGE / name) != digest:
            raise ValueError(f"Inference package mismatch: {name}")
    original = read(REFERENCE / "benchmark.json")
    if version("numpy") != original["versions"]["numpy"]:
        raise ValueError("Recheck benchmark sample with original NumPy version")
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(PACKAGE, local_files_only=True)
    mid = time.perf_counter()
    runtime = session()
    end = time.perf_counter()
    verify(rows, tokenizer, runtime)
    sample = requests(rows)
    texts = sample.text.tolist()

    def classify(t):
        return runtime.run(["logits"], encode(tokenizer, [t]))[0].argmax(-1).item()

    for t in texts[:50]:
        classify(t)
    timings = []
    for rep in range(3):
        for t in texts:
            tick = time.perf_counter_ns()
            classify(t)
            timings.append((time.perf_counter_ns() - tick) / 1e6)
        print(rep, np.percentile(timings[-500:], [50, 95, 99]), flush=True)
    np.savetxt(
        OUTPUT / "requests_ms.csv", np.array(timings).reshape(3, 500).T, delimiter=","
    )
    opts = runtime.get_session_options()
    result = dict(
        latency_ms=np.percentile(timings, [50, 95, 99]).tolist(),
        weights=GRAPH.stat().st_size,
        package=sum(p.stat().st_size for p in PACKAGE.iterdir()),
        model_ms=(end - mid) * 1000,
        tokenizer_ms=(mid - start) * 1000,
        total_ms=(end - start) * 1000,
        python=platform.python_version(),
        versions={
            k: version(k)
            for k in [
                "numpy",
                "torch",
                "transformers",
                "tokenizers",
                "onnx",
                "onnxruntime",
            ]
        },
        providers=runtime.get_providers(),
        execution=str(opts.execution_mode),
        optimization=str(opts.graph_optimization_level),
        intra=opts.intra_op_num_threads,
        inter=opts.inter_op_num_threads,
        cpu=platform.processor(),
        platform=platform.platform(),
        order_sha256=hashlib.sha256(
            sample.row_id.to_numpy(dtype="<i8").tobytes()
        ).hexdigest(),
    )
    write(OUTPUT / "benchmark.json", result)
    print(result)


INT8 = OUTPUT.parent / "onnx-int8"
INT8_PACKAGE = INT8 / "inference"
INT8_GRAPH = INT8_PACKAGE / "model.onnx"
FP32_HASH = "e3635e5fad0c1c1d65f0cb1598a435d7f83755a338751f2a98b29b589f3c080c"
MODELS = ("PyTorch FP32", "ONNX FP32", "ONNX INT8")


def check_package(folder, manifest):
    for name, digest in manifest.items():
        if sha(folder / name) != digest:
            raise ValueError(f"Package mismatch: {name}")


def quantize():
    from onnxruntime.quantization import QuantType, quantize_dynamic

    files = read(OUTPUT / "export.json")["files"]
    if files["model.onnx"] != FP32_HASH:
        raise ValueError("Unexpected FP32 graph")
    check_package(PACKAGE, files)
    INT8_PACKAGE.mkdir(exist_ok=True, parents=True)
    for name in files:
        if name != "model.onnx":
            shutil.copyfile(PACKAGE / name, INT8_PACKAGE / name)
    # ORT lowers Gemm before constant-weight MatMul quantization.
    quantize_dynamic(
        GRAPH,
        INT8_GRAPH,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,
        extra_options={"MatMulConstBOnly": True},
    )
    inspect_int8()


def inspect_int8():
    from collections import Counter

    onnx.checker.check_model(str(INT8_GRAPH), full_check=True)
    graph = onnx.load(INT8_GRAPH).graph
    weights = {p.name: p for p in graph.initializer}
    quantized = {}
    for node in graph.node:
        if node.op_type == "MatMulInteger":
            w = weights[node.input[1]]
            if w.data_type != onnx.TensorProto.INT8 or list(
                weights[node.input[3]].dims
            ) != [w.dims[1]]:
                raise ValueError("Expected signed per-channel linear weights")
            quantized[node.name] = w.name
        elif node.op_type == "Gather" and node.input[0] in weights:
            w = weights[node.input[0]]
            if w.data_type == onnx.TensorProto.UINT8:
                quantized[node.name] = w.name
    counts = Counter(node.op_type for node in graph.node)
    if counts["MatMulInteger"] != 38 or counts["MatMul"] != 12 or len(quantized) != 40:
        raise ValueError("Unexpected linear coverage")
    types = {
        v.name: v.type.tensor_type.elem_type
        for v in onnx.shape_inference.infer_shapes(
            onnx.load(INT8_GRAPH)
        ).graph.value_info
    }
    fp32 = Counter(
        n.op_type
        for n in graph.node
        if types.get(n.output[0]) == onnx.TensorProto.FLOAT
    )
    meta = dict(
        source=FP32_HASH,
        opset=OPSET,
        operators=counts,
        fp32_outputs=fp32,
        quantized=quantized,
        settings=dict(
            ops=["MatMul", "Gemm", "Gather"],
            linear_weights="QInt8 per channel",
            embedding_weights="UINT8 per tensor",
            activations="dynamic UINT8",
            reduce_range=True,
            MatMulConstBOnly=True,
        ),
        files={p.name: sha(p) for p in INT8_PACKAGE.iterdir()},
        runtime=version("onnxruntime"),
    )
    write(INT8 / "export.json", meta)
    print(counts, fp32, len(quantized), INT8_GRAPH.stat().st_size, flush=True)


def rotation(index):
    start = index % len(MODELS)
    return MODELS[start:] + MODELS[:start]


def load_backends():
    packages = (SOURCE / "best", PACKAGE, INT8_PACKAGE)
    fp = read(OUTPUT / "export.json")["files"]
    quant = read(INT8 / "export.json")
    if fp["model.onnx"] != FP32_HASH or quant["source"] != FP32_HASH:
        raise ValueError("Unexpected FP32 source")
    for package, manifest in ((PACKAGE, fp), (INT8_PACKAGE, quant["files"])):
        check_package(package, manifest)
        if any(sha(package / k) != v for k, v in fp.items() if k != "model.onnx"):
            raise ValueError("Tokenizer or label mismatch")
    models = {}
    results = {}
    for name, folder in zip(MODELS, packages, strict=True):
        start = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        mid = time.perf_counter()
        if name == MODELS[0]:
            model = load_model()
            file = folder / "model.safetensors"
        else:
            file = folder / "model.onnx"
            model = session(file)
        end = time.perf_counter()
        if name != MODELS[0]:
            if (
                model.get_providers() != ["CPUExecutionProvider"]
                or [i.shape for i in model.get_inputs()] != [["batch", "sequence"]] * 2
                or model.get_outputs()[0].shape != ["batch", 77]
            ):
                raise ValueError("Invalid runtime interface")
        models[name] = model
        results[name] = dict(
            weights=file.stat().st_size,
            package=sum(f.stat().st_size for f in folder.iterdir()),
            tokenizer_ms=(mid - start) * 1000,
            model_ms=(end - mid) * 1000,
            total_ms=(end - start) * 1000,
        )
    return models, tokenizer, results


def forward(model, batch):
    if isinstance(model, torch.nn.Module):
        return model(
            **{k: torch.from_numpy(v) for k, v in batch.items()}
        ).logits.numpy()
    return model.run(["logits"], batch)[0]


def cpu_snapshot():
    import psutil

    freq = psutil.cpu_freq()
    battery = psutil.sensors_battery()
    return dict(
        timestamp=time.time(),
        reported_mhz=freq.current if freq else None,
        plugged=battery.power_plugged if battery else None,
        available_mib=round(psutil.virtual_memory().available / 2**20),
    )


@torch.inference_mode()
def controlled_benchmark(rows):
    import psutil
    from threadpoolctl import threadpool_info

    models, tok, stats = load_backends()
    sample = requests(rows)
    order = hashlib.sha256(sample.row_id.to_numpy(dtype="<i8").tobytes()).hexdigest()
    if order != read(OUTPUT / "benchmark.json")["order_sha256"]:
        raise ValueError("Unexpected benchmark order")
    texts = sample.text.tolist()
    records = []
    times = {name: [] for name in MODELS}
    for rep in range(3):
        for name in rotation(rep):
            model = models[name]
            for t in texts[:50]:
                forward(model, encode(tok, [t])).argmax(-1).item()
            snapshot = cpu_snapshot()
            psutil.cpu_percent()
            elapsed = []
            for t in texts:
                tick = time.perf_counter_ns()
                forward(model, encode(tok, [t])).argmax(-1).item()
                elapsed.append((time.perf_counter_ns() - tick) / 1e6)
            snapshot["load_pct"] = psutil.cpu_percent()
            times[name].append(elapsed)
            result = dict(
                model=name,
                repetition=rep + 1,
                latency_ms=np.percentile(elapsed, [50, 95, 99]).tolist(),
                **snapshot,
            )
            records.append(result)
            print(result, flush=True)
    for name in MODELS:
        stats[name]["latency_ms"] = np.percentile(times[name], [50, 95, 99]).tolist()
    np.savez(INT8 / "requests_ms.npz", **times)
    opts = models[MODELS[-1]].get_session_options()
    write(
        INT8 / "benchmark.json",
        dict(
            models=stats,
            passes=records,
            order_sha256=order,
            cpu=platform.processor(),
            platform=platform.platform(),
            python=platform.python_version(),
            versions={
                k: version(k)
                for k in [
                    "numpy",
                    "torch",
                    "transformers",
                    "tokenizers",
                    "onnx",
                    "onnxruntime",
                    "psutil",
                ]
            },
            threads=[(p["prefix"], p["num_threads"]) for p in threadpool_info()],
            intra=opts.intra_op_num_threads,
            inter=opts.inter_op_num_threads,
            execution=str(opts.execution_mode),
            optimization=str(opts.graph_optimization_level),
            providers=models[MODELS[-1]].get_providers(),
        ),
    )
    print(stats, flush=True)


def compare_scores(rows, scores):
    names = list(ft.label_config()["label2id"])
    detail = {}
    report = {}
    for name, x in scores.items():
        metrics, per_class = evaluate(rows.label, x.argmax(1), names)
        report[name] = metrics
        detail[name] = per_class.F1
    frame = pd.DataFrame(detail)
    frame["support"] = per_class.Support
    deltas = []
    for name in (MODELS[2], "INT8 single"):
        col = f"{name} change pp"
        frame[col] = 100 * (frame[name] - frame[MODELS[0]])
        deltas.append(col)
    frame.sort_values(deltas).to_csv(INT8 / "per_intent.csv")
    comparisons = {}
    changes = []
    for name, reference in scores.items():
        for variant in (MODELS[2], "INT8 single"):
            if name == variant or name == "INT8 single":
                continue
            actual = scores[variant]
            ref = reference.argmax(1)
            pred = actual.argmax(1)
            diff = differences(reference, actual)
            mismatch = np.flatnonzero(ref != pred)
            comparisons[f"{name} vs {variant}"] = dict(
                **diff,
                agreement=int(len(rows) - len(mismatch)),
                fixed=int((pred[mismatch] == rows.label.to_numpy()[mismatch]).sum()),
                lost=int((ref[mismatch] == rows.label.to_numpy()[mismatch]).sum()),
            )
            if name == MODELS[0]:
                for i in mismatch:
                    row = rows.iloc[i]
                    changes.append(
                        [
                            variant,
                            int(row.row_id),
                            row.intent,
                            names[ref[i]],
                            names[pred[i]],
                            "fixed"
                            if row.label == pred[i]
                            else "lost"
                            if row.label == ref[i]
                            else "both incorrect",
                            float(reference[i, ref[i]] - reference[i, pred[i]]),
                            float(actual[i, pred[i]] - actual[i, ref[i]]),
                        ]
                    )
    pd.DataFrame(
        changes,
        columns=[
            "mode",
            "row_id",
            "intent",
            "fp32",
            "int8",
            "outcome",
            "fp32_margin",
            "int8_margin",
        ],
    ).to_csv(INT8 / "disagreements.csv", index=False)
    result = dict(metrics=report, comparisons=comparisons)
    write(INT8 / "verification.json", result)
    print(result, flush=True)


@torch.inference_mode()
def validate_int8(rows):
    models, tok, _ = load_backends()
    runtime = models[MODELS[2]]
    for n, length in [(1, 8), (2, 128), (5, 47)]:
        batch = dict(
            tok(
                rows.model_input.iloc[:n].tolist(),
                padding="max_length",
                truncation=True,
                max_length=length,
                return_tensors="np",
            )
        )
        output = forward(runtime, batch)
        if output.shape != (n, 77) or not np.isfinite(output).all():
            raise ValueError("Invalid dynamic shape or output")
    scores = {}
    for name, path in zip(MODELS[:2], [REFERENCE, OUTPUT], strict=True):
        scores[name] = np.load(path / "logits.npy")
        fresh = forward(models[name], encode(tok, rows.text.iloc[:32]))
        np.testing.assert_array_equal(fresh, scores[name][:32])
    if (
        sha(OUTPUT / "logits.npy")
        != "0cea311398e9fbd1d6b8ae0b01a7ee92d5b14b3b17e8662d93b7d832340bb142"
    ):
        raise ValueError("ONNX FP32 reference changed")
    for name, size in [(MODELS[2], 32), ("INT8 single", 1)]:
        scores[name] = np.concatenate(
            [
                forward(runtime, encode(tok, rows.text.iloc[i : i + size]))
                for i in range(0, len(rows), size)
            ]
        )
        print(name, scores[name].shape, flush=True)
    np.save(INT8 / "logits.npy", scores[MODELS[2]])
    np.save(INT8 / "single.npy", scores["INT8 single"])
    compare_scores(rows, scores)

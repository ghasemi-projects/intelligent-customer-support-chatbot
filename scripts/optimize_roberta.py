"""Export RoBERTa FP32 or evaluate the separate dynamic INT8 package."""

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from customer_support import optimization as opt

ROOT = opt.ft.PROJECT_ROOT
SOURCE = ROOT / "artifacts/roberta/verified"
RUN = SOURCE / "roberta-1-379e864bcf070693"
OUT = SOURCE.parent / "optimization"
PACKAGE = OUT / "onnx-fp32"
GRAPH = PACKAGE / "model.onnx"


def inputs():
    path = ROOT / "data/processed/banking77/transformer_validation.parquet"
    files = opt.read(RUN / "result.json")["files"]
    if (
        files["model.safetensors"]
        != "a15b353906826ec42385b12e9317630a5b2ad6137f5e2709a49eba48c2c3d169"
        or any(opt.sha(RUN / "best" / name) != digest for name, digest in files.items())
        or opt.sha(path) != opt.ft.SPLITS["validation"][1]
    ):
        raise ValueError("Source fingerprint mismatch")
    rows = pd.read_parquet(path)
    labels = opt.ft.label_config()
    if (
        len(rows) != 1000
        or not rows.row_id.is_unique
        or not rows.transformer.eq("validation").all()
        or not rows.intent.map(labels["label2id"]).equals(rows.label)
        or not rows.text.map(opt.normalize_input).equals(rows.model_input)
    ):
        raise ValueError("Invalid validation records")
    model, info = AutoModelForSequenceClassification.from_pretrained(
        RUN / "best",
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
    )
    if (
        any(info.values())
        or model.config.id2label != labels["id2label"]
        or model.dtype != torch.float32
    ):
        raise ValueError("Unexpected checkpoint")
    return rows, model.cpu().eval(), files


def export(rows, model, files):
    PACKAGE.mkdir(parents=True, exist_ok=True)
    for name in files:
        if name != "model.safetensors":
            shutil.copyfile(RUN / "best" / name, PACKAGE / name)
    tokenizer = AutoTokenizer.from_pretrained(
        PACKAGE, local_files_only=True, use_fast=True
    )
    sample = opt.encode(tokenizer, rows.text.iloc[:3])
    names = ["input_ids", "attention_mask"]
    if set(sample) != set(names):
        raise ValueError("Unexpected RoBERTa inputs")
    axes = {0: "batch", 1: "sequence"}
    torch.onnx.export(
        opt.Classifier(model).eval(),
        tuple(torch.from_numpy(sample[k]) for k in names),
        str(GRAPH),
        input_names=names,
        output_names=["logits"],
        dynamic_axes={**dict.fromkeys(names, axes), "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
        external_data=False,
    )
    onnx.checker.check_model(str(GRAPH), full_check=True)
    graph = onnx.load(GRAPH)
    if graph.opset_import[0].version != 17 or any(
        p.data_type != onnx.TensorProto.FLOAT for p in graph.graph.initializer
    ):
        raise ValueError("Unexpected opset or weights")
    meta = dict(
        run=RUN.name,
        source=files,
        validation=opt.ft.SPLITS["validation"][1],
        opset=17,
        nodes=len(graph.graph.node),
        max_length=128,
        versions=dict(
            torch=torch.__version__, onnx=onnx.__version__, runtime=opt.ort.__version__
        ),
        graph_bytes=GRAPH.stat().st_size,
        package_bytes=sum(p.stat().st_size for p in PACKAGE.iterdir()),
        files={p.name: opt.sha(p) for p in PACKAGE.iterdir()},
    )
    opt.write(OUT / "export.json", meta)
    print(meta, flush=True)


def probability_audit(rows, ref, actual):
    p, q = (opt.softmax(z, axis=1) for z in (ref, actual))
    mask = abs(p - q) > 1e-5
    p64, q64 = (opt.softmax(z.astype(float), axis=1) for z in (ref, actual))
    return dict(
        tolerance=1e-5,
        exceeded=int(mask.sum()),
        source_ids=rows.row_id.iloc[np.flatnonzero(mask.any(axis=1))].tolist(),
        max_float64=float(abs(p64 - q64).max()),
    )


@torch.inference_mode()
def verify(rows, model, files):
    meta = opt.read(OUT / "export.json")
    if meta["source"] != files or any(
        opt.sha(PACKAGE / k) != h for k, h in meta["files"].items()
    ):
        raise ValueError("ONNX package mismatch")
    tok = AutoTokenizer.from_pretrained(PACKAGE, local_files_only=True, use_fast=True)
    ort = opt.session(GRAPH)
    if (
        ort.get_providers() != ["CPUExecutionProvider"]
        or [(x.name, x.shape, x.type) for x in ort.get_inputs()]
        != [
            (k, ["batch", "sequence"], "tensor(int64)")
            for k in ("input_ids", "attention_mask")
        ]
        or [(x.name, x.shape, x.type) for x in ort.get_outputs()]
        != [("logits", ["batch", 77], "tensor(float)")]
    ):
        raise ValueError("Unexpected ONNX interface")
    shapes = [(1, 8), (2, 128), (5, 47)]
    for n, length in shapes:
        data = dict(
            tok(
                rows.model_input.iloc[:n].tolist(),
                padding="max_length",
                truncation=True,
                max_length=length,
                return_tensors="np",
            )
        )
        np.testing.assert_allclose(
            opt.forward(model, data), opt.forward(ort, data), rtol=0, atol=1e-4
        )
    print("Dynamic checks passed", shapes, flush=True)
    batches = [
        opt.encode(tok, rows.text.iloc[i : i + 16]) for i in range(0, len(rows), 16)
    ]

    def score(backend):
        return np.vstack([opt.forward(backend, b) for b in batches])

    ref = score(model)
    np.testing.assert_array_equal(ref, np.load(SOURCE / "logits.npy"))
    print("PyTorch matches prior CPU pass", flush=True)
    actual = score(ort)
    diff = opt.differences(ref, actual)
    print(diff, flush=True)
    np.testing.assert_array_equal(actual, score(ort))
    names = list(opt.ft.label_config()["label2id"])
    predictions = [x.argmax(1) for x in (ref, actual)]
    metrics = {
        name: opt.evaluate(rows.label, y, names)[0]
        for name, y in zip(["pytorch", "onnx"], predictions, strict=True)
    }
    changed = np.flatnonzero(predictions[0] != predictions[1])
    mismatches = [
        dict(
            row_id=int(rows.row_id.iloc[i]),
            label=int(rows.label.iloc[i]),
            pytorch=int(predictions[0][i]),
            onnx=int(predictions[1][i]),
            margin=float(np.diff(np.sort(ref[i])[-2:])[0]),
            max_error=float(abs(ref[i] - actual[i]).max()),
        )
        for i in changed
    ]
    np.save(OUT / "logits.npy", actual)
    report = dict(
        shape=list(actual.shape),
        batch_size=16,
        dynamic_checks=shapes,
        provider=ort.get_providers(),
        deterministic=True,
        metrics=metrics,
        differences=diff,
        probability_audit=probability_audit(rows, ref, actual),
        agreement=len(rows) - len(changed),
        disagreements=mismatches,
        logits_sha256=opt.sha(OUT / "logits.npy"),
        reference_sha256=opt.sha(SOURCE / "logits.npy"),
    )
    opt.write(OUT / "verification.json", report)
    print(report)
    if (
        mismatches
        or diff["logits"]["max"] > 1e-4
        or diff["probabilities"]["max"] > 1e-5
    ):
        raise ValueError("Inspect numerical differences")


INT8 = OUT / "onnx-int8"
INFERENCE = INT8 / "inference"
QUANT = INFERENCE / "model.onnx"
FP_HASH = "f8f4795cb646d1abe2c89dbfe86b16df318800502ce43a6d78a558c2567745d1"
AUDIT = "27edc793a2b03ed99794da80a394cd5938438dea41d0f9c9a17f8bb096f980d6"


def check_reference():
    files = opt.read(OUT / "export.json")["files"]
    audit = opt.read(OUT / "verification.json")
    if (
        files["model.onnx"] != FP_HASH
        or opt.sha(OUT / "verification.json") != AUDIT
        or opt.sha(OUT / "logits.npy") != audit["logits_sha256"]
        or opt.sha(SOURCE / "logits.npy") != audit["reference_sha256"]
    ):
        raise ValueError("Unexpected FP32 reference or numerical audit")
    opt.check_package(PACKAGE, files)
    return files


def quantize():
    from collections import Counter

    from onnxruntime.quantization import QuantType, quantize_dynamic

    files = check_reference()
    INFERENCE.mkdir(parents=True, exist_ok=True)
    ops = ["MatMul", "Gemm", "Gather"]
    if not QUANT.exists():
        for name in files:
            if name != "model.onnx":
                shutil.copyfile(PACKAGE / name, INFERENCE / name)
        quantize_dynamic(
            GRAPH,
            QUANT,
            op_types_to_quantize=ops,
            weight_type=QuantType.QInt8,
            per_channel=True,
            reduce_range=True,
            extra_options={"MatMulConstBOnly": True},
        )
    onnx.checker.check_model(str(QUANT), full_check=True)
    graph = onnx.shape_inference.infer_shapes(onnx.load(QUANT)).graph
    weights = {p.name: p for p in graph.initializer}
    types = {
        v.name: v.type.tensor_type.elem_type for v in [*graph.value_info, *graph.output]
    }
    counts = Counter(node.op_type for node in graph.node)
    floats = Counter(
        node.op_type
        for node in graph.node
        if types.get(node.output[0]) == onnx.TensorProto.FLOAT
    )
    quantized = {}
    for node in graph.node:
        if node.op_type == "MatMulInteger":
            w = weights[node.input[1]]
            if w.data_type != onnx.TensorProto.INT8 or list(
                weights[node.input[3]].dims
            ) != [w.dims[1]]:
                raise ValueError("Unexpected linear quantization")
            data = onnx.numpy_helper.to_array(w)
            if data.min() < -64 or data.max() > 64:
                raise ValueError("Expected reduced range")
            quantized[node.name] = w.name
        elif node.op_type == "Gather" and node.input[0] in weights:
            w = weights[node.input[0]]
            if w.data_type == onnx.TensorProto.UINT8:
                quantized[node.name] = w.name
    print(counts, floats, len(quantized), flush=True)
    if counts["MatMulInteger"] != 74 or counts["MatMul"] != 24:
        raise ValueError("Unexpected RoBERTa linear coverage")
    manifest = dict(
        source=FP_HASH,
        fp32_audit=AUDIT,
        operators=counts,
        fp32_outputs=floats,
        quantized=quantized,
        settings=dict(
            ops=ops,
            linear="per-channel QInt8",
            embedding="per-tensor UINT8",
            activation="dynamic UINT8",
            reduce_range=True,
            MatMulConstBOnly=True,
        ),
        files={p.name: opt.sha(p) for p in INFERENCE.iterdir()},
        runtime=opt.ort.__version__,
    )
    opt.write(INT8 / "export.json", manifest)
    print(manifest["files"]["model.onnx"], QUANT.stat().st_size, flush=True)


def runtime(path):
    model = opt.session(path)
    if (
        model.get_providers() != ["CPUExecutionProvider"]
        or [i.shape for i in model.get_inputs()] != [["batch", "sequence"]] * 2
        or model.get_outputs()[0].shape != ["batch", 77]
    ):
        raise ValueError("Invalid runtime interface")
    return model


def evaluate_quantized(rows, tokenizer):
    labels = list(opt.ft.label_config()["label2id"])
    truth = rows.label.to_numpy()
    scores = {
        "PyTorch": np.load(SOURCE / "logits.npy"),
        "ONNX": np.load(OUT / "logits.npy"),
    }
    for size in (32, 1):
        batches = [
            opt.encode(tokenizer, rows.text.iloc[i : i + size])
            for i in range(0, len(rows), size)
        ]
        model = runtime(QUANT)
        logits = np.vstack([opt.forward(model, b) for b in batches])
        del model
        model = runtime(QUANT)
        for i, b in enumerate(batches):
            np.testing.assert_array_equal(
                logits[i * size : (i + 1) * size], opt.forward(model, b)
            )
        del model
        scores[f"INT8_{size}"] = logits
        np.save(INT8 / f"logits_{size}.npy", logits)
        print("Deterministic after reload", size, flush=True)
    metrics = {}
    details = {}
    changes = []
    report = {}
    for name, x in scores.items():
        pred = x.argmax(1)
        metrics[name], detail = opt.evaluate(truth, pred, labels)
        details[name] = detail.F1
        if not name.startswith("INT8"):
            continue
        for base in ("PyTorch", "ONNX", "INT8_32"):
            if base == name:
                continue
            reference = scores[base]
            ref = reference.argmax(1)
            changed = np.flatnonzero(pred != ref)
            report[f"{name} vs {base}"] = dict(
                **opt.differences(reference, x),
                agreement=len(rows) - len(changed),
                corrected=int((pred[changed] == truth[changed]).sum()),
                new_errors=int((ref[changed] == truth[changed]).sum()),
            )
            if base == "ONNX":
                for i in changed:
                    changes.append(
                        dict(
                            method=name,
                            row_id=int(rows.row_id.iloc[i]),
                            truth=labels[truth[i]],
                            fp32=labels[ref[i]],
                            int8=labels[pred[i]],
                        )
                    )
    frame = pd.DataFrame(details)
    frame["support"] = detail.Support
    for name in ("INT8_32", "INT8_1"):
        frame[name + "_delta_pp"] = 100 * (frame[name] - frame.ONNX)
    frame.sort_values("INT8_1_delta_pp").to_csv(INT8 / "per_intent.csv")
    pd.DataFrame(changes).to_csv(INT8 / "changes.csv", index=False)
    result = dict(
        metrics=metrics,
        comparisons=report,
        deterministic=True,
        validation=opt.ft.SPLITS["validation"][1],
        fp32_batch=16,
    )
    opt.write(INT8 / "verification.json", result)
    print(result, flush=True)


@torch.inference_mode()
def benchmark(rows, model, tokenizer):
    import hashlib
    import platform
    import time

    import psutil
    from threadpoolctl import threadpool_info

    models = dict(zip(opt.MODELS, [model, runtime(GRAPH), runtime(QUANT)], strict=True))
    folders = [RUN / "best", PACKAGE, INFERENCE]
    sample = opt.requests(rows)
    texts = sample.text.tolist()
    times = {name: [] for name in models}
    records = []
    for rep in range(3):
        for name in opt.rotation(rep):
            backend = models[name]
            for t in texts[:50]:
                opt.forward(backend, opt.encode(tokenizer, [t])).argmax(-1).item()
            snapshot = opt.cpu_snapshot()
            psutil.cpu_percent()
            elapsed = []
            for t in texts:
                tick = time.perf_counter_ns()
                opt.forward(backend, opt.encode(tokenizer, [t])).argmax(-1).item()
                elapsed.append((time.perf_counter_ns() - tick) / 1e6)
            times[name].append(elapsed)
            record = dict(
                model=name,
                repetition=rep + 1,
                latency_ms=np.percentile(elapsed, [50, 95, 99]).tolist(),
                load_pct=psutil.cpu_percent(),
                **snapshot,
            )
            records.append(record)
            print(record, flush=True)
    stats = {}
    for name, folder in zip(models, folders, strict=True):
        stats[name] = dict(
            package_bytes=sum(p.stat().st_size for p in folder.iterdir()),
            latency_ms=np.percentile(times[name], [50, 95, 99]).tolist(),
        )
    for item in stats.values():
        item["speedup_vs_pytorch"] = (
            np.array(stats[opt.MODELS[0]]["latency_ms"]) / item["latency_ms"]
        ).tolist()
        item["compression_vs_pytorch"] = (
            stats[opt.MODELS[0]]["package_bytes"] / item["package_bytes"]
        )
    np.savez(INT8 / "requests_ms.npz", **times)
    opt.write(
        INT8 / "benchmark.json",
        dict(
            models=stats,
            passes=records,
            order_sha256=hashlib.sha256(
                sample.row_id.to_numpy(dtype="<i8").tobytes()
            ).hexdigest(),
            threads=[(p["prefix"], p["num_threads"]) for p in threadpool_info()],
            torch_threads=torch.get_num_threads(),
            cpu=platform.processor(),
            warmup=50,
            count=len(texts),
            batch_size=1,
        ),
    )
    print(stats, flush=True)


def run_int8(benchmark_only=False):
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        if not (INT8 / "export.json").exists():
            quantize()
        files = check_reference()
        manifest = opt.read(INT8 / "export.json")
        if manifest["source"] != FP_HASH or any(
            manifest["files"][k] != v for k, v in files.items() if k != "model.onnx"
        ):
            raise ValueError("Unexpected quantization source or tokenizer")
        opt.check_package(INFERENCE, manifest["files"])
        rows, model, _ = inputs()
        tokenizer = AutoTokenizer.from_pretrained(
            INFERENCE, local_files_only=True, use_fast=True
        )
        if not benchmark_only:
            evaluate_quantized(rows, tokenizer)
        benchmark(rows, model, tokenizer)
        check_reference()
        opt.write(
            INT8 / "fingerprints.json",
            {
                p.relative_to(INT8).as_posix(): opt.sha(p)
                for p in INT8.rglob("*")
                if p.is_file() and p.name != "fingerprints.json"
            },
        )


def compare_classifiers():
    """Compare frozen intent classifiers without calibration or OOS routing."""
    import time

    import joblib
    from threadpoolctl import threadpool_info, threadpool_limits

    from customer_support.data.baseline import MODEL_SHA256, load_baseline

    dest = ROOT / "artifacts/classifier_comparison"
    dest.mkdir(exist_ok=True)
    data = ROOT / "data/processed/banking77"
    baseline = ROOT / "artifacts/baseline"
    lr = baseline / "model.joblib"
    metadata = opt.read(baseline / "model.json")
    pool, mapping = load_baseline(data)
    if (
        metadata["protocol"]["dataset"] != MODEL_SHA256
        or mapping != metadata["mapping"]
        or opt.sha(lr) != metadata["report"]["sha256"]
        or metadata["report"]["sha256"]
        != "b69f915ad74f8d8758a90fe0985d7592c6c32ec983483808d4421d9458b12a51"
    ):
        raise ValueError("Unexpected baseline")
    _, rows = opt.ft.load_splits()
    rows = rows.reset_index(drop=True)
    fields = ["row_id", "group", "model_input", "label", "baseline"]
    pd.testing.assert_frame_equal(
        rows[fields],
        pool.set_index("row_id").loc[rows.row_id].reset_index()[fields],
        check_dtype=False,
    )
    oof = pd.read_parquet(baseline / "oof_predictions.parquet")
    pd.testing.assert_frame_equal(
        oof[["baseline", "label"]], pool.set_index("row_id")[["baseline", "label"]]
    )
    folders = {
        "DistilBERT FP32": opt.PACKAGE,
        "DistilBERT INT8": opt.INT8_PACKAGE,
        "RoBERTa FP32": PACKAGE,
        "RoBERTa INT8": INFERENCE,
    }
    manifests = [
        opt.read(opt.OUTPUT / "export.json")["files"],
        opt.read(opt.INT8 / "export.json")["files"],
        check_reference(),
        opt.read(INT8 / "export.json")["files"],
    ]
    hashes = [
        opt.FP32_HASH,
        "cfd0df88d275d8cf66de21e81f8be9f339f8a0b07b4ef26d3192cb71dd632d0d",
        FP_HASH,
        "f4618c37c6e8df4d4aa35c973cf45016a54067009a2a6e6ccce7aae2b90c2316",
    ]
    sizes = {"LR": lr.stat().st_size}
    classifier = joblib.load(lr)
    np.testing.assert_array_equal(classifier.classes_, np.arange(77))
    backends = {}
    for (name, folder), manifest, digest in zip(
        folders.items(), manifests, hashes, strict=True
    ):
        opt.check_package(folder, manifest)
        if (
            manifest["model.onnx"] != digest
            or opt.read(folder / "config.json")["id2label"] != mapping["id_to_intent"]
        ):
            raise ValueError("Unexpected graph or label order")
        sizes[name] = sum((folder / k).stat().st_size for k in manifest)
        backends[name] = (
            runtime(folder / "model.onnx"),
            AutoTokenizer.from_pretrained(folder, local_files_only=True, use_fast=True),
        )
    print("Validated model packages and 1000 overlapping rows", flush=True)

    def predict(name, text):
        if name == "LR":
            return int(classifier.predict([opt.normalize_input(text)])[0])
        engine, tok = backends[name]
        return opt.forward(engine, opt.encode(tok, [text])).argmax(-1).item()

    predictions = rows[["row_id", "intent", "label"]].copy()
    predictions["LR OOF"] = oof.loc[rows.row_id, "prediction"].to_numpy()
    names = list(sizes)
    metrics = {}
    details = {}
    labels = [mapping["id_to_intent"][str(i)] for i in range(77)]
    with threadpool_limits(limits=1):
        for name in ["LR OOF", *names]:
            if name != "LR OOF":
                predictions[name] = [predict(name, t) for t in rows.text]
            metrics[name], details[name] = opt.evaluate(
                rows.label, predictions[name], labels
            )
            print(name, metrics[name], flush=True)
        for name, file in [
            ("DistilBERT INT8", opt.INT8 / "single.npy"),
            ("RoBERTa INT8", INT8 / "logits_1.npy"),
        ]:
            np.testing.assert_array_equal(predictions[name], np.load(file).argmax(1))
        predictions.to_csv(dest / "predictions.csv", index=False)
        pd.concat(details, names=["model", "intent"]).to_csv(dest / "per_intent.csv")
        opt.write(dest / "metrics.json", metrics)
        sample = opt.requests(rows).iloc[:300]
        texts = sample.text.tolist()
        timings = {name: [] for name in names}
        passes = []
        for rep in range(len(names)):
            for name in names[rep:] + names[:rep]:
                for t in texts[:50]:
                    predict(name, t)
                elapsed = []
                results = []
                for t in texts:
                    start = time.perf_counter_ns()
                    pred = predict(name, t)
                    elapsed.append((time.perf_counter_ns() - start) / 1e6)
                    results.append(pred)
                np.testing.assert_array_equal(
                    results, predictions.loc[sample.index, name]
                )
                timings[name].append(elapsed)
                passes.append(
                    dict(
                        name=name,
                        round=rep + 1,
                        latency=np.percentile(elapsed, [50, 95, 99]).tolist(),
                        **opt.cpu_snapshot(),
                    )
                )
                print(rep + 1, name, passes[-1]["latency"], flush=True)
        threads = [(p["prefix"], p["num_threads"]) for p in threadpool_info()]
        if any(n != 1 for _, n in threads):
            raise ValueError("Unexpected thread count")
    np.savez(dest / "timings.npz", **timings)
    latency = {
        name: np.percentile(v, [50, 95, 99]).tolist() for name, v in timings.items()
    }
    opt.write(
        dest / "benchmark.json",
        dict(
            latency_ms=latency,
            package_bytes=sizes,
            threads=threads,
            passes=passes,
            ids=sample.row_id.tolist(),
            warmup=50,
            validation=opt.ft.SPLITS["validation"][1],
            models=[metadata["report"]["sha256"], *hashes],
        ),
    )
    print(sizes, latency)


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Quantize the audited FP32 graph and compare CPU runtimes",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare five frozen classifiers on validation requests",
    )
    args = parser.parse_args()
    if args.compare:
        compare_classifiers()
        sys.exit(0)
    if args.int8:
        run_int8()
        sys.exit(0)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    inputs_and_model = inputs()
    if not GRAPH.exists():
        export(*inputs_and_model)
    verify(*inputs_and_model)

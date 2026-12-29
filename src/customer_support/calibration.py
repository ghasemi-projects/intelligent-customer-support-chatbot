"""Single-temperature calibration for the frozen BANKING77 CPU deployment."""

import hashlib
import json
from importlib.metadata import version

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.metrics import f1_score

from customer_support.data.export import FROZEN
from customer_support.data.loader import PROJECT_ROOT
from customer_support.data.preparation import normalize_input
from customer_support.transformer import label_config

CONFIG = PROJECT_ROOT / "configs/model_deployment.json"
DATA = PROJECT_ROOT / "data/processed/banking77/calibration.parquet"
OUTPUT = PROJECT_ROOT / "artifacts/roberta/calibration"
ROBERTA_SHA = "f4618c37c6e8df4d4aa35c973cf45016a54067009a2a6e6ccce7aae2b90c2316"
CALIBRATION_SHA = "738ca8aa1debad686930502f4f6dca18e68ceb0ba9ec96e8aa7850c0ac91e3ab"
BINS = 15


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def calibration_rows():
    metadata = read(DATA.with_name("metadata.json"))
    if (
        metadata["assignment_sha256"] != FROZEN
        or metadata["counts"]["calibration"] != 500
        or metadata["sha256"][DATA.name] != CALIBRATION_SHA
        or sha(DATA) != CALIBRATION_SHA
    ):
        raise ValueError("Frozen calibration metadata or partition changed")
    rows = pd.read_parquet(DATA)
    if (
        len(rows) != 500
        or rows.isna().any().any()
        or not rows.row_id.is_unique
        or not rows[["allocation", "baseline", "transformer"]]
        .eq("calibration")
        .all()
        .all()
        or rows.group.nunique() != 488
        or not rows.model_input.str.casefold().is_unique
        or rows.model_input.eq("").any()
        or not rows.text.map(normalize_input).equals(rows.model_input)
        or set(rows.label) != set(range(77))
        or not rows.intent.map(label_config()["label2id"]).equals(rows.label)
    ):
        raise ValueError("Invalid identities, text, assignments or labels")
    return rows


def load_runtime(config):
    import onnxruntime as ort
    from transformers import AutoTokenizer

    folder = PROJECT_ROOT / config["tokenizer_path"]
    model = PROJECT_ROOT / config["model_path"]
    labels = PROJECT_ROOT / config["labels_path"]
    runtime = config["runtime"]
    tok = config["tokenizer"]
    roberta = config["model"] == "FacebookAI/roberta-base"
    if (
        model != folder / "model.onnx"
        or labels != folder / ("config.json" if roberta else "labels.json")
        or set(config["sha256"]) != {p.name for p in folder.iterdir()}
        or any(
            sha(folder / file) != digest for file, digest in config["sha256"].items()
        )
    ):
        raise ValueError("Deployment package mismatch")
    metadata = read(labels)
    expected = json.loads(json.dumps(label_config()))
    if (
        any(metadata.get(k) != v for k, v in expected.items())
        or (
            roberta
            and (
                metadata["model_type"] != "roberta"
                or config["sha256"]["model.onnx"] != ROBERTA_SHA
            )
        )
        or config["num_labels"] != 77
        or config["batch_size"] != 1
        or config["max_length"] != 128
        or config["quantization"] != "dynamic INT8"
        or config["normalization"]
        != f"{normalize_input.__module__}.{normalize_input.__name__}"
        or not all(
            tok[k] for k in ("use_fast", "local_files_only", "truncation", "padding")
        )
        or any(version(k) != tok[k] for k in ("transformers", "tokenizers"))
        or ort.__version__ != runtime["onnxruntime"]
        or runtime["providers"] != ["CPUExecutionProvider"]
    ):
        raise ValueError("Unexpected deployment configuration")
    options = ort.SessionOptions()
    options.intra_op_num_threads = runtime["intra_op_num_threads"]
    options.inter_op_num_threads = runtime["inter_op_num_threads"]
    options.execution_mode = getattr(ort.ExecutionMode, runtime["execution_mode"])
    options.graph_optimization_level = getattr(
        ort.GraphOptimizationLevel, runtime["graph_optimization_level"]
    )
    session = ort.InferenceSession(
        str(model), sess_options=options, providers=runtime["providers"]
    )
    active = session.get_session_options()
    if (
        session.get_providers() != runtime["providers"]
        or active.intra_op_num_threads != 1
        or active.inter_op_num_threads != 1
        or active.execution_mode != ort.ExecutionMode.ORT_SEQUENTIAL
        or active.graph_optimization_level != ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    ):
        raise ValueError("Runtime differs from the frozen CPU protocol")
    tokenizer = AutoTokenizer.from_pretrained(
        folder, use_fast=tok["use_fast"], local_files_only=tok["local_files_only"]
    )
    if (
        not tokenizer.is_fast
        or tokenizer.padding_side != "right"
        or (roberta and tokenizer.add_prefix_space)
        or [i.name for i in session.get_inputs()] != ["input_ids", "attention_mask"]
        or session.get_outputs()[0].shape != ["batch", 77]
    ):
        raise ValueError("Unexpected tokenizer or runtime interface")
    return session, tokenizer, metadata["id2label"]


def classify(session, tokenizer, normalized):
    batch = tokenizer(
        [normalized], padding=True, truncation=True, max_length=128, return_tensors="np"
    )
    logits = session.run(["logits"], dict(batch))[0]
    if logits.shape != (1, 77) or not np.isfinite(logits).all():
        raise ValueError("Invalid single-request logits")
    return logits.astype(np.float64)


def infer(rows, config):
    session, tokenizer, _ = load_runtime(config)
    return np.vstack(
        [classify(session, tokenizer, normalize_input(text)) for text in rows.text]
    )


def scaled_logits(logits, temperature):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    if scaled.ndim != 2 or not np.isfinite(scaled).all():
        raise ValueError("Invalid scaled logits")
    return scaled


def probabilities(logits, temperature=1.0):
    p = np.exp(log_softmax(scaled_logits(logits, temperature), axis=1))
    if (
        not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1
        or not np.allclose(p.sum(1), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Invalid probability distribution")
    return p


def fit_temperature(logits, y):
    """Minimize mean NLL in log temperature with an analytic derivative."""
    idx = np.arange(len(y))

    def objective(log_t):
        z = scaled_logits(logits, np.exp(log_t[0]))
        lp = log_softmax(z, axis=1)
        grad = (z[idx, y] - (np.exp(lp) * z).sum(1)).mean()
        return -lp[idx, y].mean(), np.array([grad])

    result = minimize(objective, [0.0], jac=True, method="BFGS", options={"gtol": 1e-8})
    temperature = float(np.exp(result.x[0]))
    if (
        not result.success
        or temperature <= 0
        or not np.isfinite([temperature, result.fun, *result.jac]).all()
        or result.fun > objective([0.0])[0] + 1e-12
    ):
        raise RuntimeError(result.message)
    return temperature, dict(
        method="BFGS on log(T)",
        initial_temperature=1.0,
        success=bool(result.success),
        message=str(result.message),
        iterations=int(result.nit),
        evaluations=int(result.nfev),
        gradient=float(result.jac[0]),
    )


def bin_statistics(confidence, correct):
    edges = np.linspace(0, 1, BINS + 1)
    ids = np.searchsorted(edges[1:-1], confidence, side="right")
    count = np.bincount(ids, minlength=BINS)
    frame = pd.DataFrame(dict(lower=edges[:-1], upper=edges[1:], count=count))
    for name, value in (("confidence", confidence), ("accuracy", correct)):
        frame[name] = np.bincount(ids, weights=value, minlength=BINS) / frame[
            "count"
        ].replace(0, np.nan)
    frame["contribution"] = (
        (frame.confidence - frame.accuracy).abs() * count / len(ids)
    ).fillna(0)
    return frame


def brier_score(p, y):
    residual = p.copy()
    residual[np.arange(len(y)), y] -= 1
    return float(np.mean(np.sum(residual**2, axis=1)))


def diagnostics(logits, y, temperature):
    p = probabilities(logits, temperature)
    pred = p.argmax(1)
    confidence = p.max(1)
    correct = pred == y
    bins = bin_statistics(confidence, correct)
    lp = log_softmax(scaled_logits(logits, temperature), axis=1)
    metrics = dict(
        ECE=bins.contribution.sum(),
        Brier=brier_score(p, y),
        NLL=-lp[np.arange(len(y)), y].mean(),
        accuracy=correct.mean(),
        macro_f1=f1_score(
            y, pred, average="macro", labels=range(p.shape[1]), zero_division=0
        ),
        mean_confidence=confidence.mean(),
        correct_confidence=confidence[correct].mean(),
        incorrect_confidence=confidence[~correct].mean(),
    )
    return metrics, bins, pred, confidence


def calibrate():
    config = read(CONFIG)
    if config["sha256"]["model.onnx"] != ROBERTA_SHA:
        raise ValueError("Expected the selected RoBERTa model")
    rows = calibration_rows()
    logits = infer(rows, config)
    y = rows.label.to_numpy(dtype=int)
    t, optimizer = fit_temperature(logits, y)
    np.testing.assert_allclose(t, fit_temperature(logits, y)[0], rtol=0, atol=1e-12)
    predictions = rows[["row_id", "group", "label", "intent"]].copy()
    predictions["prediction"] = logits.argmax(1)
    metrics = {}
    bins = {}
    for name, temp in (("before", 1.0), ("after", t)):
        metrics[name], bins[name], pred, confidence = diagnostics(logits, y, temp)
        np.testing.assert_array_equal(pred, predictions.prediction)
        predictions[name] = confidence
        metrics[name]["confidence_percentiles"] = dict(
            zip(
                ("p05", "p25", "p50", "p75", "p95"),
                np.percentile(confidence, [5, 25, 50, 75, 95]).tolist(),
                strict=True,
            )
        )
    for key in ("accuracy", "macro_f1"):
        if metrics["before"][key] != metrics["after"][key]:
            raise ValueError("Unexpected classification change")
    result = dict(
        temperature=t,
        optimizer=optimizer,
        metrics=metrics,
        scope="Calibration-set fitting diagnostics",
        deployment=config,
        config_sha256=sha(CONFIG),
        dataset_sha256=CALIBRATION_SHA,
        assignment_sha256=FROZEN,
        rows=len(rows),
        groups=rows.group.nunique(),
        versions={k: version(k) for k in ("numpy", "scipy", "scikit-learn")},
        definitions=dict(
            ECE="Top-label absolute confidence-accuracy gap weighted by bin frequency. 15 equal-width bins [lower, upper), last includes 1.",
            Brier="Mean per-record sum of squared deviations from one-hot labels across all 77 classes, range [0,2].",
            NLL="Mean negative log probability of the true class in nats.",
            confidence="Maximum class probability, averaged overall and by correctness.",
            accuracy="Fraction of correct top-label predictions.",
            macro_f1="Unweighted mean F1 over all 77 labels.",
        ),
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT / "logits.npy", logits)
    predictions.to_csv(OUTPUT / "predictions.csv", index=False)
    pd.concat(bins, names=["stage", "bin"]).to_csv(OUTPUT / "bins.csv")
    (OUTPUT / "temperature.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(t, optimizer, metrics)

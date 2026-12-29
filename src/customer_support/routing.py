"""Standalone intent routing with a single cosine kNN acceptance gate."""

from importlib.metadata import version

import numpy as np
import pandas as pd

from customer_support import advanced_oos as adv
from customer_support.data.preparation import normalize_input

cal = adv.cal


def settings():
    cfg = cal.read(cal.CONFIG)
    fit = cal.read(cal.CONFIG.with_name("model_calibration.json"))
    gate = cal.read(cal.CONFIG.with_name("oos_deployment.json"))
    idx = gate["index"]
    if (
        cal.sha(cal.CONFIG) != fit["model_config_sha256"]
        or cfg["sha256"]["model.onnx"] != fit["model_sha256"]
        or fit["method"] != "global_temperature_scaling"
        or fit["temperature"] != 1.0264583448273876
        or gate["runtime"] != cfg["runtime"]
        or gate["batch_size"] != cfg["batch_size"]
        or cfg["batch_size"] != 1
        or gate["policy"] != "cosine_knn"
        or gate["confidence_gate"] is not False
        or gate["k"] != 10
        or gate["aggregation"] != "mean"
        or gate["accept_if_similarity_gte"] != 0.809428244829178
        or gate["model"] != "BAAI/bge-small-en-v1.5"
        or cal.PROJECT_ROOT / gate["directory"] != adv.OUT
        or idx["revision"] != adv.REV
        or idx["files"] != adv.FILES
        or idx["data"] != adv.TRAIN
        or idx["processing"] != "normalize_input/CLS/L2/512/batch16/no-prefix"
        or idx["ort"] != version("onnxruntime")
        or idx["tokenizers"] != version("tokenizers")
        or np.__version__ != gate["numpy"]
        or any(
            version(k) != cfg["tokenizer"][k] for k in ("transformers", "tokenizers")
        )
    ):
        raise ValueError("Frozen routing configuration mismatch")
    return cfg, fit, gate


def decision(logits, similarity, temperature, gate, labels):
    if not np.isfinite(similarity) or logits.shape != (1, 77):
        raise ValueError("Invalid routing inputs")
    p = cal.probabilities(logits, temperature)[0]
    prediction = int(p.argmax())
    accepted = bool(similarity >= gate["accept_if_similarity_gte"])
    return dict(
        prediction=prediction,
        confidence=float(p[prediction]),
        similarity=similarity,
        accepted=accepted,
        intent=labels[str(prediction)] if accepted else None,
        fallback=None if accepted else gate["fallback"],
    )


class Router:
    """Handle standalone requests after contextual slot resolution."""

    def __init__(self):
        from transformers import AutoTokenizer

        cfg, fit, self.gate = settings()
        self.temperature = fit["temperature"]
        folder = cal.PROJECT_ROOT / cfg["tokenizer_path"]
        path = adv.OUT / "index.npy"
        if (
            any(cal.sha(folder / f) != h for f, h in cfg["sha256"].items())
            or cal.sha(path) != self.gate["index"]["sha256"]
        ):
            raise ValueError("Deployment package mismatch")
        self.index = np.load(path)
        if (
            list(self.index.shape) != self.gate["shape"]
            or str(self.index.dtype) != self.gate["dtype"]
        ):
            raise ValueError("Invalid index")
        self.labels = cal.read(folder / "labels.json")["id2label"]
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, use_fast=True
        )
        self.model = adv.session(folder / "model.onnx")
        self.length = cfg["max_length"]
        self.encode = adv.encoder()

    def route(self, text):
        text = normalize_input(text)
        inputs = self.tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=self.length,
            return_tensors="np",
        )
        logits = self.model.run(["logits"], dict(inputs))[0].astype(float)
        score = adv.similarity(self.index, self.encode([text])[0])
        return decision(logits, score, self.temperature, self.gate, self.labels)


def verify():
    router = Router()
    rows = adv.oos.development()
    for file, digest in router.gate["verification_sha256"].items():
        if cal.sha(adv.OUT / file) != digest:
            raise ValueError("Modified development evidence")
    saved = pd.read_csv(adv.OUT / "scores.csv", converters={"MSP": float, "kNN": float})
    if len(saved) != 1337 or not rows[["source_id", "split"]].equals(
        saved[["source_id", "split"]]
    ):
        raise ValueError("Development row mismatch")
    errors = []
    delta = 0.0
    for i, text in enumerate(rows.text):
        result = router.route(text)
        ref = saved.iloc[i]
        delta = max(delta, abs(result["similarity"] - ref.kNN))
        if (
            result["accepted"] != ref.kNN_accepted
            or result["prediction"] != ref.prediction
            or abs(result["confidence"] - ref.MSP) > 1e-12
        ):
            errors.append(i)
    print(
        "Verified",
        len(saved),
        "rows. Max score difference",
        delta,
        "mismatches",
        len(errors),
    )
    if errors:
        raise ValueError(errors[:10])

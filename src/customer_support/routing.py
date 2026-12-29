"""Standalone intent routing with a single cosine kNN acceptance gate."""

import json
from importlib.metadata import version

import numpy as np
import pandas as pd
from scipy.special import softmax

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
        or fit["temperature"] != 1.2253886342232994
        or fit["model_sha256"] != cal.ROBERTA_SHA
        or fit["model"] != cfg["model"]
        or fit["run"] != cfg["run"]
        or fit["calibration_data_sha256"] != cal.CALIBRATION_SHA
        or fit["assignment_sha256"] != cal.FROZEN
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
    """Create once and reuse across standalone requests."""

    MAX_REQUEST_CHARS = 4096

    def __init__(self):
        cfg, fit, self.gate = settings()
        self.temperature = fit["temperature"]
        path = adv.OUT / "index.npy"
        if cal.sha(path) != self.gate["index"]["sha256"]:
            raise ValueError("Reference index mismatch")
        self.index = np.load(path)
        if (
            list(self.index.shape) != self.gate["shape"]
            or str(self.index.dtype) != self.gate["dtype"]
        ):
            raise ValueError("Invalid index")
        self.model, self.tokenizer, self.labels = cal.load_runtime(cfg)
        self.encode = adv.encoder()

    @classmethod
    def validate_input(cls, text: str) -> None:
        """Check raw input before normalization or contextual processing."""
        if not isinstance(text, str):
            raise TypeError("Expected a text request")
        if len(text) > cls.MAX_REQUEST_CHARS:
            raise ValueError(f"Request exceeds {cls.MAX_REQUEST_CHARS} characters")
        if not text.strip():
            raise ValueError("Request cannot be blank")
        if "\x00" in text or any("\ud800" <= ch <= "\udfff" for ch in text):
            raise ValueError("Invalid request text")

    def analyze(self, text: str) -> dict:
        """Return the classifier hypothesis even when routing rejects it."""
        self.validate_input(text)
        result = self.route(text)
        return {
            "predicted_intent": self.labels[str(result["prediction"])],
            "calibrated_confidence": result["confidence"],
            "oos_similarity": float(result["similarity"]),
            "accepted": result["accepted"],
            "rejection_reason": result["fallback"],
        }

    def route(self, text):
        return self.route_with_logits(text)[0]

    def route_with_logits(self, text):
        text = normalize_input(text)
        logits = cal.classify(self.model, self.tokenizer, text)
        score = adv.similarity(self.index, self.encode([text])[0])
        return decision(logits, score, self.temperature, self.gate, self.labels), logits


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
    cfg, fit, gate = settings()
    path = cal.OUTPUT / "temperature.json"
    if (
        cal.sha(path) != fit["fit_sha256"]
        or cal.read(path)["temperature"] != fit["temperature"]
        or cal.sha(cal.OUTPUT / "logits.npy") != fit["logits_sha256"]
    ):
        raise ValueError("Calibration evidence mismatch")
    logits = cal.infer(rows, cfg)
    expected = logits.argmax(1)
    confidence = softmax(logits / fit["temperature"], axis=1).max(1)
    print("Standalone reference ready", flush=True)
    records = [router.route(text) for text in rows.text]
    replay = pd.DataFrame(records)
    np.testing.assert_array_equal(replay.prediction, expected)
    np.testing.assert_allclose(replay.confidence, confidence, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(replay.accepted, saved.kNN_accepted)
    np.testing.assert_array_equal(replay.similarity, saved.kNN)
    for i, record in enumerate(records):
        if record["intent"] != (
            router.labels[str(expected[i])] if record["accepted"] else None
        ) or record["fallback"] != (None if record["accepted"] else gate["fallback"]):
            raise ValueError(f"Incorrect route at {i}")
    print("Routes verified, repeating with reloaded sessions", flush=True)
    del router
    repeat = Router()
    for i, text in enumerate(rows.text):
        if repeat.route(text) != records[i]:
            raise ValueError(f"Non-deterministic route at {i}")
    bank = rows.label >= 0
    accepted = bank & replay.accepted
    result = dict(
        rows=len(rows),
        accepted_bank=int(accepted.sum()),
        correct_accepted=int((accepted & replay.prediction.eq(rows.label)).sum()),
        accepted_oos=int((~bank & replay.accepted).sum()),
        changed_bank=int((bank & replay.prediction.ne(saved.prediction)).sum()),
        changed_oos=int((~bank & replay.prediction.ne(saved.prediction)).sum()),
        max_confidence_error=float(abs(replay.confidence - confidence).max()),
        deterministic=True,
        acceptance_changes=0,
        model=fit["model_sha256"],
        config=cal.sha(cal.CONFIG),
        gate=cal.sha(cal.CONFIG.with_name("oos_deployment.json")),
    )
    out = cal.OUTPUT.parent / "routing"
    out.mkdir(exist_ok=True, parents=True)
    pd.concat([rows[["source_id", "split", "label"]], replay], axis=1).to_csv(
        out / "replay.csv", index=False
    )
    np.save(out / "logits.npy", logits)
    (out / "verification.json").write_text(json.dumps(result, indent=2))
    print(result)

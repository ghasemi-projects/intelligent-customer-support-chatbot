import numpy as np
import pytest

from customer_support.routing import Router, cal, decision


def test_analyze_preserves_hypothesis_and_gate(monkeypatch):
    router = Router.__new__(Router)
    router.labels = {"1": "age_limit"}
    gate = cal.read(cal.CONFIG.with_name("oos_deployment.json"))
    cut = gate["accept_if_similarity_gte"]
    logits = np.zeros((1, 77))
    logits[0, 1] = 0.1
    for score, accepted in [(cut, True), (cut - 0.01, False)]:
        route = decision(logits, score, 1.2253886342232994, gate, router.labels)
        monkeypatch.setattr(router, "route", lambda text, result=route: result)
        assert router.analyze("Am I old enough?") == {
            "predicted_intent": "age_limit",
            "calibrated_confidence": route["confidence"],
            "oos_similarity": score,
            "accepted": accepted,
            "rejection_reason": None if accepted else gate["fallback"],
        }


def test_analyze_rejects_invalid_input_before_inference():
    router = Router.__new__(Router)
    for value in (None, 42, b"card"):
        with pytest.raises(TypeError):
            router.analyze(value)
    for text in ("", " \t\n", "\x00", "\ud800", "x" * (Router.MAX_REQUEST_CHARS + 1)):
        with pytest.raises(ValueError):
            router.analyze(text)


def test_only_similarity_controls_acceptance():
    gate = cal.read(cal.CONFIG.with_name("oos_deployment.json"))
    fit = cal.read(cal.CONFIG.with_name("model_calibration.json"))
    cut = gate["accept_if_similarity_gte"]
    assert cut == 0.809428244829178 and gate["confidence_gate"] is False
    logits = np.zeros((1, 77))
    logits[0, 1] = 0.1
    result = decision(logits, cut, fit["temperature"], gate, {"1": "example"})
    assert result["intent"] == "example" and result["confidence"] < 0.02
    assert result["confidence"] == cal.probabilities(logits, 1.2253886342232994)[0, 1]
    logits[0, 1] = 100
    result = decision(
        logits, np.nextafter(cut, 0), fit["temperature"], gate, {"1": "example"}
    )
    assert (
        result["intent"] is None and result["fallback"] == "uncertain_or_out_of_scope"
    )


def test_selected_classifier_and_calibration_are_bound():
    fit = cal.read(cal.CONFIG.with_name("model_calibration.json"))
    cfg = cal.read(cal.CONFIG)
    assert cfg["model"] == fit["model"] == "FacebookAI/roberta-base"
    assert cfg["batch_size"] == 1 and cfg["max_length"] == 128
    assert cfg["sha256"]["model.onnx"] == fit["model_sha256"] == cal.ROBERTA_SHA
    assert cfg["labels_path"].endswith("/config.json")
    assert fit["assignment_sha256"] == cal.FROZEN
    assert fit["calibration_data_sha256"] == cal.CALIBRATION_SHA

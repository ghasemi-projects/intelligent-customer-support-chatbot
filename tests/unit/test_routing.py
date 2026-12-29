import numpy as np

from customer_support.routing import cal, decision


def test_only_similarity_controls_acceptance():
    gate = cal.read(cal.CONFIG.with_name("oos_deployment.json"))
    fit = cal.read(cal.CONFIG.with_name("model_calibration.json"))
    cut = gate["accept_if_similarity_gte"]
    assert cut == 0.809428244829178 and gate["confidence_gate"] is False
    logits = np.zeros((1, 77))
    logits[0, 1] = 0.1
    result = decision(logits, cut, fit["temperature"], gate, {"1": "example"})
    assert result["intent"] == "example" and result["confidence"] < 0.02
    assert result["confidence"] == cal.probabilities(logits, 1.0264583448273876)[0, 1]
    logits[0, 1] = 100
    result = decision(
        logits, np.nextafter(cut, 0), fit["temperature"], gate, {"1": "example"}
    )
    assert (
        result["intent"] is None and result["fallback"] == "uncertain_or_out_of_scope"
    )

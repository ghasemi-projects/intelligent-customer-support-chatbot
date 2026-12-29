"""Numerical and metric checks for scalar temperature scaling."""

import numpy as np
import pytest

from customer_support.calibration import (
    bin_statistics,
    brier_score,
    fit_temperature,
    probabilities,
)


@pytest.mark.parametrize("temperature", [0, -1, np.nan, np.inf])
def test_temperature_requires_positive_finite_value(temperature):
    with pytest.raises(ValueError, match="Temperature"):
        probabilities([[0, 1]], temperature)


def test_softmax_stability_and_prediction_preservation():
    logits = np.array(
        [[10000, 9999, -10000], [-10000, -10000, -9999]], dtype=np.float32
    )
    p = probabilities(logits, 2.0)
    assert p.dtype == np.float64 and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(1), 1)
    np.testing.assert_array_equal(p.argmax(1), logits.argmax(1))
    np.testing.assert_allclose(
        p, probabilities(logits - logits.max(1, keepdims=True), 2.0)
    )


def test_fixed_bins_and_brier_convention():
    bins = bin_statistics(np.array([0.6, 0.61, 1.0]), np.array([True, False, True]))
    assert len(bins) == 15 and bins.loc[9, "count"] == 2 and bins.loc[14, "count"] == 1
    assert bins.contribution.sum() == pytest.approx(2 / 3 * (0.605 - 0.5))
    p = np.array([[0.7, 0.2, 0.1], [0.0, 0.0, 1.0]])
    assert brier_score(p, np.array([0, 1])) == pytest.approx((0.14 + 2) / 2)


@pytest.mark.parametrize("target", [0.5, 2.0])
def test_known_temperature(target):
    # Three of four identical requests have class 0, so optimal odds are 3:1.
    logits = np.tile([target * np.log(3), 0.0], (4, 1))
    t, info = fit_temperature(logits, np.array([0, 0, 0, 1]))
    assert info["success"] and t == pytest.approx(target, abs=1e-6)

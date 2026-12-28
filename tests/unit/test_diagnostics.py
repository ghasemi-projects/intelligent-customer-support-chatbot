import joblib
import numpy as np
import pandas as pd
import pytest

from customer_support.diagnostics import (
    CHANGES,
    align,
    benchmark,
    confusions,
    perturb,
    pipeline,
    robustness,
    roundtrip,
)


def test_oof_coverage_and_direction():
    rows = pd.DataFrame(
        {"row_id": [7, 3, 5], "label": [0, 0, 1], "baseline": ["a", "b", "b"]}
    )
    a = rows.set_index("row_id").assign(prediction=[1, 1, 0])
    frame = align(rows, [a.iloc[1:], a.iloc[:1]])
    assert frame.index.tolist() == [7, 3, 5]
    with pytest.raises(ValueError):
        align(rows, [a, a])
    with pytest.raises(ValueError):
        align(rows, [a.assign(baseline="a")])
    matrix, pairs = confusions(frame, ["cash", "card", "transfer"])
    assert matrix.shape == (3, 3)
    assert pairs.iloc[0].tolist() == ["cash", "card", 2, 1, 3]


def test_amounts_and_matched_denominators():
    assert perturb("Got $20 of $100", "amount") == "Got $40 of $200"
    for text in ["$1 charge", "PIN 1234", "$100.30", "paid $50 on day 2"]:
        assert perturb(text, "amount") == text
    data = pd.DataFrame({"label": [0, 1], "prediction": [0, 0]})
    for kind in CHANGES:
        data[kind] = pd.array([1, None], dtype="Int64")
    assert robustness(data).loc["amount"].tolist() == [1, 1, 1, 0, 100]


def test_complete_inference_after_reload(tmp_path):
    texts = ["cash withdrawal", "card delivery", "send transfer"] * 3
    model = pipeline().fit(texts, [0, 1, 2] * 3)
    path = tmp_path / "model.joblib"
    assert roundtrip(model, texts, path) >= 0
    loaded = joblib.load(path)
    np.testing.assert_array_equal(
        loaded.predict_proba(["  cash   withdrawal "]), model.predict_proba(texts[:1])
    )
    result = benchmark(loaded, texts, warmup=1, count=3, repeats=2)
    assert 0 < result["P50 ms"] <= result["P95 ms"] <= result["P99 ms"]

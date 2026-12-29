"""Guard the FP32 comparison and Phase 5 request sequence."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from customer_support import optimization as opt


def test_each_runtime_occupies_each_position_once():
    orders = [opt.rotation(i) for i in range(3)]
    assert all(set(order) == set(opt.MODELS) for order in orders)
    assert all(set(column) == set(opt.MODELS) for column in zip(*orders, strict=True))


def test_fp32_comparison():
    logits = np.zeros((2, 77), dtype=np.float32)
    assert opt.differences(logits, logits)["probabilities"]["max"] == 0
    changed = logits.copy()
    changed[0, 0] = 1e-5
    delta = opt.differences(logits, changed)
    assert delta["logits"]["max"] == pytest.approx(1e-5)
    assert 0 < delta["probabilities"]["mean"] < delta["probabilities"]["max"]
    with pytest.raises(ValueError):
        opt.differences(logits, logits[:, :76])
    changed[1, 2] = np.nan
    with pytest.raises(ValueError):
        opt.differences(logits, changed)


def test_request_sequence_and_preprocessing():
    rows = pd.DataFrame({"text": [f"request {i}" for i in range(1000)]})
    expected = np.random.default_rng(42).choice(rows.text.tolist(), 500, replace=False)
    assert opt.requests(rows).text.tolist() == expected.tolist()

    def tokenize(texts, **kwargs):
        assert texts == ["Don't pay $20!"]
        assert kwargs == dict(
            padding=True, truncation=True, max_length=128, return_tensors="np"
        )
        return {"input_ids": [[101, 102]]}

    assert opt.encode(tokenize, ["  Don't  pay $20! "])["input_ids"] == [[101, 102]]

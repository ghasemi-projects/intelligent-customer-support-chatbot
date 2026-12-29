"""Configuration and epoch reporting checks without model fitting."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")

from customer_support import finetune as run


def test_schedule_and_metrics(tmp_path):
    args = run.ft.training_args(tmp_path, fp16=False)
    assert (args.adam_beta1, args.adam_beta2, args.adam_epsilon) == (0.9, 0.999, 1e-8)
    assert args.logging_strategy == args.save_strategy == args.eval_strategy == "epoch"
    for batch in (32, 16, 8, 4, 2, 1):
        batches = (7999 + batch - 1) // batch
        accumulation = 32 // batch
        assert (batches + accumulation - 1) // accumulation == run.STEPS
    pred = SimpleNamespace(label_ids=np.arange(77), predictions=np.eye(77))
    assert run.metrics(pred) == dict.fromkeys(
        ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"), 1.0
    )


def test_epoch_history_and_completion():
    row = dict(epoch=1, step=250)
    scores = run.metrics(
        SimpleNamespace(label_ids=np.arange(77), predictions=np.eye(77))
    )
    attrs = {"early_stopping_patience_counter": 0}
    state = dict(
        global_step=250,
        max_steps=3750,
        stateful_callbacks={"EarlyStoppingCallback": {"attributes": attrs}},
        log_history=[
            dict(row, loss=2.1, learning_rate=1e-5, train_seconds=120, micro_batch=32),
            dict(row, eval_loss=1.5, **{"eval_" + k: v for k, v in scores.items()}),
        ],
    )
    assert run.history(state).eval_macro_f1.tolist() == [1.0]
    assert not run.finished(state)
    attrs["early_stopping_patience_counter"] = 3
    assert run.finished(state)
    attrs["early_stopping_patience_counter"] = 0
    assert run.finished(dict(state, global_step=3750))
    with pytest.raises(ValueError):
        run.history(dict(state, global_step=500))

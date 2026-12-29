"""Regression checks for the positive OOS class and the MSP policy."""

import numpy as np
import pandas as pd

from customer_support.oos import decide, select, sweep


def test_equal_scores_are_never_split():
    scores = np.array([0.9, 0.7, 0.7, 0.4])
    table = sweep(scores, [False, False, True, True], [True, False, False, False])
    row = table.loc[table.threshold == np.nextafter(0.7, 1.0)].iloc[0]
    assert (row.tp, row.fp, row.tn, row.fn) == (2, 1, 1, 0)
    assert row.f1 == 0.8 and row.coverage == 0.25
    assert row.accepted_intent_accuracy == 1
    assert not (table.tp + table.fp).eq(2).any()


def test_selection_constraint_and_both_ties():
    candidates = pd.DataFrame(
        dict(
            threshold=[0.8, 0.7, 0.6, 0.5, 0.4],
            acceptance=[0.89, 0.9, 0.91, 0.91, 0.95],
            f1=[1.0, 0.8, 0.8, 0.8, 0.7],
        )
    )
    assert select(candidates)["threshold"] == 0.5


def test_accept_equality_and_fallback():
    logits = np.arange(77, dtype=float)
    result = decide(logits, 0, 1.02)
    assert decide(logits, result["confidence"], 1.02) == result
    rejected = decide(logits, np.nextafter(result["confidence"], 1.0), 1.02)
    assert not rejected["accepted"] and rejected["intent"] is None
    assert rejected["fallback"] == "uncertain_or_out_of_scope"

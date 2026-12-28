"""Checks for train-only features, validation isolation and fixed-label metrics."""

import numpy as np
import pandas as pd
import pytest

from customer_support.baseline import (
    build_pipeline,
    cross_validate,
    evaluate,
    train_pipeline,
)
from customer_support.data.baseline import folds, load_baseline, validate_labels
from customer_support.data.splitting import FOLDS, official_mapping


def test_pipeline_configuration():
    model = build_pipeline("balanced")
    vec = model["tfidf"]
    clf = model["classifier"]
    assert vec.ngram_range == (1, 2) and vec.min_df == 1 and vec.sublinear_tf
    assert vec.stop_words is None
    assert {"don't", "not", "don't cancel"} <= set(
        vec.build_analyzer()("don't cancel not now")
    )
    assert (clf.alpha, clf.solver, clf.max_iter, clf.random_state) == (
        1,
        "lbfgs",
        1000,
        42,
    )
    assert clf.l1_ratio == 0.0
    assert clf.class_weight == "balanced"
    assert build_pipeline()["classifier"].class_weight is None


@pytest.mark.parametrize("weight", [None, "balanced"])
def test_multinomial_l2_objective(weight):
    """At C=1, the weighted loss gradient balances W, excluding the intercept."""
    x = np.array([[1, 0], [0, 1], [1, 1], [0, 2], [0, 3], [2, 2]], dtype=float)
    y = np.array([0, 1, 2, 1, 1, 2])
    clf = build_pipeline(weight)["classifier"].fit(x, y)
    residual = clf.predict_proba(x) - np.eye(3)[y]
    if weight:
        residual *= (len(y) / (3 * np.bincount(y)[y]))[:, None]
    np.testing.assert_allclose(
        (residual.T @ x + clf.coef_) / len(y), 0, atol=2 * clf.tol
    )
    np.testing.assert_allclose(residual.mean(axis=0), 0, atol=2 * clf.tol)


def test_training_only_vocabulary():
    train = pd.DataFrame(
        {
            "model_input": [
                "cancel transfer",
                "cancel transfer",
                "track transfer",
                "track transfer",
            ],
            "label": [0, 0, 1, 1],
            "group": ["private"] * 4,
        }
    )
    model, _ = train_pipeline(train)
    model.predict(["unseen transfer"] * 2)
    assert set(model["tfidf"].vocabulary_) == {
        "cancel",
        "track",
        "transfer",
        "cancel transfer",
        "track transfer",
    }


@pytest.fixture
def pool():
    names = {i: f"intent_{76 - i}" for i in range(77)}
    rows = pd.DataFrame(
        {
            "row_id": range(100, 485),
            "label": list(names) * 5,
            "intent": list(names.values()) * 5,
            "group": range(385),
            "baseline": [k for k in FOLDS for _ in names],
            "model_input": [f"token{i} {k}" for k in FOLDS for i in names],
        }
    )
    return rows, official_mapping(names)


def test_label_consistency(pool):
    rows, mapping = pool
    validate_labels(rows, mapping)
    with pytest.raises(ValueError, match="Inconsistent"):
        validate_labels(rows.assign(label=rows.label[::-1].to_numpy()), mapping)


def test_fixed_label_scores():
    scores, detail = evaluate([0, 0, 1], [0, 0, 0], ["a", "b"])
    assert scores == pytest.approx(
        {
            "Accuracy": 2 / 3,
            "Macro precision": 1 / 3,
            "Macro recall": 0.5,
            "Macro F1": 0.4,
            "Weighted F1": 1.6 / 3,
        }
    )
    assert detail.loc["b", "F1"] == 0


def test_assignment_guards(pool):
    rows, _ = pool
    with pytest.raises(ValueError, match="leakage"):
        folds(rows.assign(group=rows.label))
    with pytest.raises(ValueError, match="Invalid"):
        folds(rows.assign(baseline="other"))
    with pytest.raises(ValueError, match="missing class"):
        folds(rows.iloc[1:])
    for name, (a, b) in zip(FOLDS, folds(rows), strict=True):
        assert rows.iloc[b].baseline.eq(name).all()
        assert rows.iloc[a].baseline.ne(name).all()


def test_oof_isolation(pool, monkeypatch):
    rows, mapping = pool
    calls = []

    def checked(train, weight):
        model, info = train_pipeline(train, weight)
        (held,) = set(FOLDS) - set(train.baseline)
        assert held not in model["tfidf"].vocabulary_
        assert set(train.baseline) <= model["tfidf"].vocabulary_.keys()
        calls.append((held, weight))
        return model, info

    monkeypatch.setattr("customer_support.baseline.train_pipeline", checked)
    results, oof = cross_validate(rows.sample(frac=1, random_state=42), mapping)
    assert len(set(calls)) == len(results) == 10
    assert oof.index.is_unique and set(oof.index) == set(rows.row_id)
    for model in ["Unweighted", "Balanced"]:
        assert oof[model].equals(oof.label)
    with pytest.raises(ValueError, match="Duplicate"):
        cross_validate(rows.assign(row_id=1), mapping)


def test_frozen_file_guard(tmp_path):
    (tmp_path / "model_development.parquet").write_bytes(b"modified")
    with pytest.raises(ValueError, match="fingerprint"):
        load_baseline(tmp_path)

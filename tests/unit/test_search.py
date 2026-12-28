"""Cross-validation and baseline diagnostic invariants."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import issparse

from customer_support import search
from customer_support.data.baseline import folds
from customer_support.data.splitting import FOLDS, official_mapping
from customer_support.diagnostics import intervals, perturb, roundtrip
from customer_support.search import Spec


def test_training_folds_keep_groups_intact():
    rows = pd.DataFrame(
        {
            "group": np.arange(385) // 77,
            "label": list(range(77)) * 5,
            "baseline": np.repeat(FOLDS, 77),
        }
    )
    splits = folds(rows)
    assert sorted(np.concatenate([b for _, b in splits])) == list(range(len(rows)))
    for (a, b), (_, again) in zip(splits, folds(rows), strict=True):
        assert set(rows.group.iloc[a]).isdisjoint(rows.group.iloc[b])
        assert set(rows.label.iloc[b]) == set(range(77))
        np.testing.assert_array_equal(b, again)
    with pytest.raises(ValueError, match="missing class"):
        folds(rows.iloc[1:])


def test_paired_metrics_resample_whole_groups():
    y = np.array([0, 1, 0, 1])
    pred = np.array([0, 1, 1, 0])
    bounds, change = intervals(
        y, {"Balanced": pred, "perfect": y}, [1, 1, 2, 2], draws=500
    )
    np.testing.assert_array_equal(bounds.loc["Balanced"], [0, 1, 0, 1])
    np.testing.assert_array_equal(bounds.loc["perfect"], [1] * 4)
    np.testing.assert_array_equal(change.loc["Balanced"], [0] * 4)
    np.testing.assert_array_equal(change.loc["perfect"], [0, 1, 0, 1])


def test_perturbation_variants():
    text = "Track {{Card Number}}"
    for kind, expected in {
        "case": text.swapcase(),
        "mask": "Track SLOT",
        "spacing": "  Track   {{Card   Number}}  ",
        "punctuation": text + "?!",
        "typo": "Tarck {{Card Number}}",
    }.items():
        assert perturb(text, kind) == perturb(text, kind) == expected


def test_union_serialization(tmp_path):
    model = Spec("union", 5, 1, 2.0).pipeline()
    assert model["classifier"].alpha == 0.5
    x = ["close my account", "cancel my transfer", "track card", "track delivery"]
    model.fit(x, [0, 0, 1, 1])
    assert roundtrip(model, x, tmp_path / "baseline.joblib") >= 0


@pytest.mark.parametrize("spec", search.stage_a())
def test_sparse_features_use_training_only(spec):
    pipeline = spec.pipeline()
    assert pipeline["classifier"].class_weight == "balanced"
    vectorizer = pipeline["tfidf"]
    train = ["charge disputed"] * 3 + ["unknown fee"] * 3
    matrix = vectorizer.fit_transform(train)
    held = vectorizer.transform(["zzzzzz"])
    assert issparse(matrix) and issparse(held)
    assert matrix.nnz and held.nnz == 0
    assert held.shape[1] == matrix.shape[1]
    branches = (
        dict(vectorizer.transformer_list)
        if spec.family == "union"
        else {spec.family: vectorizer}
    )
    for kind, branch in branches.items():
        assert branch.min_df == 3 and branch.sublinear_tf
        if kind == "word":
            assert branch.ngram_range == (
                1,
                2 if spec.family == "union" else spec.order,
            )
        else:
            assert branch.analyzer == "char_wb" and branch.ngram_range == (
                3,
                spec.order,
            )


def test_stages_and_ties():
    def frame(score):
        return pd.DataFrame(
            {"Macro F1": [score] * 5, "Features": [50] * 5, "Converged": [True] * 5}
        )

    a = {s: frame(0.7) for s in search.stage_a()}
    b = search.stage_b(a)
    assert search.stage_b(dict(reversed(a.items()))) == b
    assert len(set(b)) == 12 and len({s.family for s in b}) == 2
    assert {s.C for s in b} == set(search.C_VALUES)
    scores = {s: frame(0.75 if s.C == 2 else 0.7) for s in b}
    c = search.stage_c(scores, b)
    assert len(set(c)) == 6
    assert all(s.C == 2 for s in c)
    assert {(s.min_df, s.balanced) for s in c} == {(1, True), (2, True), (3, False)}
    assert (
        len(
            set(a)
            | set(b)
            | set(c)
            | {search.REFERENCE, replace(search.REFERENCE, balanced=False)}
        )
        == 25
    )
    bad = frame(0.9)
    bad.loc[0, "Converged"] = False
    assert search.ranking((b[0], bad)) > search.ranking((b[0], frame(0.7)))


def test_fold_resume_and_cache_invalidation(tmp_path, monkeypatch):
    labels = {i: f"intent_{i}" for i in range(77)}
    mapping = official_mapping(labels)
    rows = pd.DataFrame(
        dict(
            row_id=range(385),
            group=range(385),
            label=list(labels) * 5,
            intent=list(labels.values()) * 5,
            baseline=np.repeat(FOLDS, 77),
            model_input=["pay bill"] * 385,
        )
    )
    splits = folds(rows)
    context = search.protocol(rows, mapping)
    calls = []

    def fit(rows, a, b, intents, spec, key, folder):
        assert set(rows.iloc[a].group).isdisjoint(rows.iloc[b].group)
        calls.append(key["fold"])
        search.write_cache(folder, key, {"Macro F1": 0.5})

    monkeypatch.setattr(search, "fit_fold", fit)

    def run():
        search.measure(
            rows, mapping, [search.REFERENCE], tmp_path, context, splits, jobs=1
        )

    run()
    run()
    assert calls == list(FOLDS)
    key = search.identity(context, search.REFERENCE, FOLDS[1])
    path = tmp_path / (search.digest(key) + ".json")
    path.write_text(path.read_text().replace("0.5", "0.9"))
    run()
    assert calls == [*FOLDS, FOLDS[1]]
    for field, value in [
        ("dataset", "changed"),
        ("inputs", "changed"),
        ("versions", []),
    ]:
        assert (
            search.read_cache(
                tmp_path,
                search.identity({**context, field: value}, search.REFERENCE, FOLDS[1]),
            )
            is None
        )
    assert (
        search.read_cache(tmp_path, search.identity(context, Spec(), FOLDS[1])) is None
    )
    assert context != search.protocol(
        rows.assign(baseline=rows.baseline[::-1].to_numpy()), mapping
    )

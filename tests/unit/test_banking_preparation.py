"""BANKING77 preparation invariants using synthetic rows."""

import pandas as pd
import pytest

from customer_support.data.grouping import leakage_groups, similar_pairs
from customer_support.data.preparation import (
    banking_key,
    banking_sources,
    normalize_input,
)
from customer_support.data.splitting import (
    FOLDS,
    audit_partitions,
    development_roles,
    official_mapping,
)


def test_banking_text_preserves_financial_and_linguistic_cues():
    text = " \nCafe\u0301\tI can't  pay \u00a31,200.50! Ref A-02, recievd\u200b "
    expected = "Caf\u00e9 I can't pay \u00a31,200.50! Ref A-02, recievd\u200b"
    assert normalize_input(text) == expected
    assert banking_key(text) == expected.casefold()
    assert banking_key("top-up") != banking_key("top up")


def test_only_approved_aliases():
    aliases = {1290: 1246, 1724: 1710, 4595: 4594, 6965: 6910}
    raw = pd.DataFrame(
        {
            "text": ["a", "b", "c", "d", "a\n", " b", "c ", "\nd", "other"],
            "label": [0] * 9,
        },
        index=[*aliases.values(), *aliases, 8],
    )
    raw.attrs["split"] = "train"
    rows = banking_sources(raw, {0: "x"}).set_index("row_id")
    assert rows.representative.to_dict() == {
        **aliases,
        **{i: i for i in aliases.values()},
        8: 8,
    }
    assert rows.text.to_dict() == raw.text.to_dict()
    raw.loc[8, "text"] = "a"
    with pytest.raises(ValueError, match="approved"):
        banking_sources(raw, {0: "x"})
    raw.attrs["split"] = "test"
    with pytest.raises(ValueError, match="training"):
        banking_sources(raw, {0: "x"})


def test_source_order_not_alphabetical():
    names = {i: f"intent_{76 - i}" for i in range(77)}
    names[53] = "reverted_card_payment?"
    names[51] = "Refund_not_showing_up"
    m = official_mapping(names)
    assert all(
        m["intent_to_id"][v] == i and m["id_to_intent"][str(i)] == v
        for i, v in names.items()
    )
    with pytest.raises(ValueError):
        official_mapping({**names, 0: names[1]})


def test_reviewed_link_and_transitive_group():
    ids = [3160, 2002, 4500]
    rows = pd.DataFrame({"representative": ids})
    edges = similar_pairs(
        pd.Series(["abcdefgh", "other", "abcdefghi"], index=ids), 0.75
    )
    g = leakage_groups(rows, edges, 0.75, constraints=[(2002, 3160)])
    assert g.to_dict() == dict.fromkeys(ids, 2002)
    assert g.equals(
        leakage_groups(rows.iloc[::-1], edges, 0.75, constraints=[(3160, 2002)])
    )


@pytest.mark.parametrize("seed", [42, 17])
@pytest.mark.parametrize("design", ["allocation", "baseline", "transformer"])
def test_development_coverage_and_leakage(seed, design):
    rows = pd.DataFrame(
        {
            "intent": ["a", "b"] * 200,
            "group": [i // 2 if i < 80 else i for i in range(400)],
        }
    )
    plan = development_roles(rows, seed=seed)
    pd.testing.assert_frame_equal(
        plan, development_roles(rows.iloc[::-1], seed=seed).sort_index()
    )
    assert plan.allocation.value_counts().to_dict() == {
        "model": 360,
        "threshold": 20,
        "calibration": 20,
    }
    assert len(FOLDS) == 5
    assert plan.groupby(rows.group).nunique().eq(1).all().all()
    for reserve in ("calibration", "threshold"):
        mask = plan.allocation.eq(reserve)
        assert plan.baseline.eq(reserve).equals(mask)
        assert plan.transformer.eq(reserve).equals(mask)
        assert rows.group[mask].value_counts().eq(2).sum() == 2
    assert plan.transformer.value_counts().to_dict() == {
        "train": 320,
        "validation": 40,
        "threshold": 20,
        "calibration": 20,
    }
    for fold in FOLDS:
        held = plan.baseline.eq(fold)
        assert held.sum() == 72
        assert (
            set(rows.intent[held])
            == set(rows.intent[plan.baseline.isin(FOLDS) & ~held])
            == {"a", "b"}
        )
    roles = plan[design]
    assert pd.crosstab(rows.intent, roles).gt(0).all().all()
    linked = rows.assign(
        partition=roles,
        **{
            c: rows.index
            for c in ("row_id", "representative", "text", "model_input", "key")
        },
    )
    names = tuple(sorted(roles.unique()))
    empty = pd.DataFrame(columns=["left", "right"])
    assert not audit_partitions(linked, empty, names=names).to_numpy().any()
    a, b = [roles[roles == k].index[0] for k in ("calibration", "threshold")]
    with pytest.raises(ValueError, match="leakage"):
        audit_partitions(linked, empty, names=names, constraints=[(a, b)])
    linked.loc[b, "key"] = a
    with pytest.raises(ValueError, match="leakage"):
        audit_partitions(linked, empty, names=names)

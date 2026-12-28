"""Group allocation and leakage checks."""

import pandas as pd
import pytest

from customer_support.data.splitting import allocate, audit_partitions, official_mapping


def test_mapping_order_and_coverage():
    names = {i: f"label_{76 - i}" for i in range(77)}
    assert official_mapping(names) == official_mapping(dict(reversed(names.items())))
    with pytest.raises(ValueError):
        official_mapping({**names, 77: "extra"})
    with pytest.raises(ValueError):
        official_mapping({i: names[i] for i in range(76)})


def test_group_assignment():
    rows = pd.DataFrame(
        {"intent": ["a", "b"] * 20, "group": [i for i in range(20) for _ in range(2)]}
    )
    options = dict(
        names=("model", "calibration", "threshold"), ratios=(0.7, 0.15, 0.15)
    )
    split = allocate(rows, **options)
    assert split.equals(allocate(rows.iloc[::-1], **options).sort_index())
    assert split.groupby(rows.group).nunique().max() == 1
    assert split.value_counts().to_dict() == {
        "model": 28,
        "calibration": 6,
        "threshold": 6,
    }
    assert rows.intent.groupby(split).nunique().eq(2).all()
    with pytest.raises(ValueError):
        allocate(rows.iloc[:2], **options)


def test_audit_rejects_crossing_edges_and_templates():
    names = ("model", "calibration", "threshold")
    rows = pd.DataFrame(
        {
            "partition": names,
            **{
                k: [1, 2, 3]
                for k in [
                    "representative",
                    "text",
                    "model_input",
                    "key",
                    "template",
                    "group",
                    "row_id",
                ]
            },
        }
    )
    edges = pd.DataFrame({"left": [1], "right": [3]})
    assert not audit_partitions(rows, edges.iloc[:0], names=names).to_numpy().any()
    with pytest.raises(ValueError, match="leakage"):
        audit_partitions(rows, edges, names=names)
    for field in ("template", "text", "model_input"):
        changed = rows.copy()
        changed.loc[1, field] = 1
        with pytest.raises(ValueError, match="leakage"):
            audit_partitions(changed, edges.iloc[:0], names=names)

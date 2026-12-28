"""Regression checks for preparation and leakage grouping."""

import pandas as pd
import pytest

from customer_support.data.grouping import leakage_groups, similar_pairs
from customer_support.data.preparation import (
    consolidate,
    mask_placeholders,
    normalize_input,
    punctuation_key,
    template_key,
)


def test_input_preserves_content():
    text = " \tCafe\u0301  don't\ncancel  #123.45!  accouny "
    result = normalize_input(text)
    assert result == "Caf\u00e9 don't cancel #123.45! accouny"
    assert normalize_input(result) == result
    assert punctuation_key(result) == "caf\u00e9 don t cancel 123 45 accouny"


def test_placeholder_views():
    text = "Use {{Account Type}} 12!"
    assert normalize_input(text) == text
    assert punctuation_key(text) == "use account type 12"
    assert normalize_input(mask_placeholders(text)) == "Use SLOT 12!"
    assert (
        template_key(text)
        == template_key("use {{Account Category}} 17")
        == "use slot number"
    )


def test_representative_and_conflicts():
    rows = pd.DataFrame(
        {
            "row_id": [8, 1, 3],
            "intent": ["a", "a", "b"],
            "key": ["same", "same", "other"],
        }
    )
    result = consolidate(rows)
    assert result.representative.tolist() == [1, 3, 1]
    pd.testing.assert_frame_equal(result, consolidate(rows.iloc[::-1]))
    rows.loc[0, "intent"] = "b"
    with pytest.raises(ValueError, match="Conflicting intents"):
        consolidate(rows)


def test_prefix_search_includes_boundary():
    keys = pd.Series(["abcdefgh", "abcdefghi", "abcde", "other"])
    pairs = similar_pairs(keys)
    assert pairs.values.tolist() == [[0, 1, 0.8]]
    pd.testing.assert_frame_equal(pairs, similar_pairs(keys.iloc[::-1]))


def test_lower_jaccard_floor_and_short_keys():
    keys = pd.Series(["", "abc", "abcdefghijk", "abcdefghijklmn"])
    pairs = similar_pairs(keys, minimum=0.70)
    assert pairs.values.tolist() == [[2, 3, 0.7]]
    assert similar_pairs(keys, minimum=0.75).empty
    sources = pd.DataFrame({"representative": keys.index, "template": keys})
    assert leakage_groups(sources, pairs, 0.7).tolist() == [0, 1, 2, 2]
    with pytest.raises(ValueError, match="coverage"):
        leakage_groups(sources, pairs, 0.65)


def test_transitive_groups_across_templates_and_labels():
    rows = pd.DataFrame(
        {
            "representative": [1, 1, 2, 3, 4, 5],
            "template": list("abbcde"),
            "intent": list("aaabbb"),
        }
    )
    pairs = pd.DataFrame([(2, 3, 0.8), (3, 4, 0.9)], columns=["left", "right", "score"])
    groups = leakage_groups(rows, pairs, 0.8)
    assert groups.to_dict() == {1: 1, 2: 1, 3: 1, 4: 1, 5: 5}
    assert leakage_groups(rows, pairs, 0.9).tolist() == [1, 1, 3, 3, 5]
    pd.testing.assert_series_equal(
        groups, leakage_groups(rows.iloc[::-1], pairs.iloc[::-1], 0.8)
    )

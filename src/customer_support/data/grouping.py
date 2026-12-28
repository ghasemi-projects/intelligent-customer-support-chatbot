"""Exact prefix search and deterministic leakage groups."""

from collections import Counter, defaultdict
from fractions import Fraction

import pandas as pd


def similar_pairs(keys: pd.Series, minimum: float = 0.80) -> pd.DataFrame:
    """Find all nonempty five-gram set matches at or above the given Jaccard floor."""
    if not 0 < minimum <= 1:
        raise ValueError("Expected a similarity threshold in (0, 1]")
    ratio = Fraction(str(minimum))
    num, den = ratio.numerator, ratio.denominator
    if not keys.index.is_unique or not keys.is_unique:
        raise ValueError("Expected distinct IDs and comparison keys")
    grams = {
        i: {t[j : j + 5] for j in range(max(1, len(t) - 4))}
        for i, t in keys.sort_index().items()
        if t
    }
    freq = Counter(g for row in grams.values() for g in row)
    index = defaultdict(list)
    hits = []
    for i, row in grams.items():
        candidates = set()
        # At most floor(n * (1 - minimum)) grams can be absent from a match.
        prefix = len(row) * (den - num) // den + 1
        for g in sorted(row, key=lambda g: (freq[g], g))[:prefix]:
            candidates.update(index[g])
            index[g].append(i)
        for j in sorted(candidates):
            other = grams[j]
            if den * min(len(row), len(other)) < num * max(len(row), len(other)):
                continue
            common = len(row & other)
            union = len(row) + len(other) - common
            if den * common >= num * union:
                hits.append((j, i, common / union))
    result = pd.DataFrame(hits, columns=["left", "right", "score"])
    result.attrs["minimum"] = minimum
    return result


def leakage_groups(
    sources: pd.DataFrame, pairs: pd.DataFrame, threshold: float, *, constraints=()
) -> pd.Series:
    """Union every source template and qualifying edge, including cross-label links."""
    if not pairs.attrs.get("minimum", 0.8) <= threshold <= 1:
        raise ValueError("Threshold outside pair search coverage")
    parent = {i: i for i in sorted(sources.representative.unique())}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def link(a, b):
        x, y = root(a), root(b)
        parent[max(x, y)] = min(x, y)

    if "template" in sources:
        first = {}
        for i, t in zip(sources.representative, sources.template, strict=True):
            link(i, first.setdefault(t, i))
    for a, b in constraints:
        link(a, b)
    for a, b, score in pairs.itertuples(index=False, name=None):
        if score >= threshold:
            link(a, b)
    return pd.Series({i: root(i) for i in parent}, name="group")

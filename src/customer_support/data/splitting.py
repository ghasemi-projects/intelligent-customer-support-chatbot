"""Deterministic group allocation and partition checks."""

from itertools import combinations
from math import isclose
from random import Random

import pandas as pd


def official_mapping(labels):
    """Keep the original ClassLabel IDs and exact spelling."""
    if set(labels) != set(range(77)) or len(set(labels.values())) != 77:
        raise ValueError("Expected 77 unique BANKING77 labels indexed 0 to 76")
    return {
        "intent_to_id": {v: k for k, v in labels.items()},
        "id_to_intent": {str(k): labels[k] for k in range(77)},
    }


def allocate(rows, seed=42, *, names, ratios, balance_sizes=False):
    """Optionally apportion repeated groups by size before filling class quotas."""
    if rows[["intent", "group"]].isna().any().any():
        raise ValueError("Missing group or intent")
    rng = Random(seed)
    if (
        len(names) != len(ratios)
        or len(set(names)) != len(names)
        or not isclose(sum(ratios), 1)
        or min(ratios) <= 0
    ):
        raise ValueError("Invalid partition quotas")
    remaining = {
        k: [n * r for r in ratios] for k, n in rows.intent.value_counts().items()
    }
    groups = {}
    for group, intent in zip(rows.group, rows.intent, strict=True):
        counts = groups.setdefault(group, {})
        counts[intent] = counts.get(intent, 0) + 1
    order = sorted(groups)
    rng.shuffle(order)
    order.sort(key=lambda g: -sum(groups[g].values()))
    assigned = {}
    deficits = {}
    for group in order:
        counts = groups[group]
        size = sum(counts.values())
        if balance_sizes and size > 1:
            # Raw class deficits otherwise send every early group to the largest pool.
            gains = deficits.setdefault(size, [0.0] * len(names))
            for j, ratio in enumerate(ratios):
                gains[j] += ratio
        else:
            gains = [
                sum(n * remaining[k][i] for k, n in counts.items())
                for i in range(len(names))
            ]
        i = rng.choice([j for j, v in enumerate(gains) if v == max(gains)])
        if balance_sizes and size > 1:
            gains[i] -= 1
        assigned[group] = names[i]
        for k, n in counts.items():
            remaining[k][i] -= n
    result = rows.group.map(assigned)
    if any(set(rows.intent[result == name]) != set(remaining) for name in names):
        raise ValueError("Incomplete class coverage")
    return result


FOLDS = tuple(f"fold_{i}" for i in range(1, 6))


def _apportion(rows, seed, names, ratios):
    """Correct quota rounding with singleton moves of least class-count cost."""
    roles = allocate(rows, seed, names=names, ratios=ratios, balance_sizes=True)
    targets = {
        name: round(len(rows) * r) for name, r in zip(names, ratios, strict=True)
    }
    targets[names[0]] += len(rows) - sum(targets.values())
    excess = {name: int(roles.eq(name).sum()) - targets[name] for name in names}
    counts = pd.crosstab(rows.intent, roles)
    residual = counts.astype(float)
    for name, r in zip(names, ratios, strict=True):
        residual[name] -= counts.sum(axis=1) * r
    singles = sorted(rows.index[~rows.group.duplicated(False)])
    Random(seed).shuffle(singles)
    available = {}
    for idx in singles:
        available.setdefault((roles.at[idx], rows.intent.at[idx]), []).append(idx)
    while max(excess.values()) > 0:
        moves = [
            (residual.at[label, dst] - residual.at[label, src], src, dst, label)
            for (src, label), ids in available.items()
            if ids and excess[src] > 0 and counts.at[label, src] > 1
            for dst in names
            if excess[dst] < 0
        ]
        if not moves:
            break  # Keep groups and class coverage intact if exact quotas are infeasible.
        _, src, dst, label = min(moves)
        roles.at[available[src, label].pop()] = dst
        for name, change in ((src, -1), (dst, 1)):
            counts.at[label, name] += change
            residual.at[label, name] += change
            excess[name] += change
    return roles


def development_roles(rows, seed=42):
    """Share the two reserves across baseline CV and the fixed Transformer split."""
    if not rows.index.is_unique:
        raise ValueError("Expected unique development IDs")
    primary = _apportion(
        rows, seed, ("model", "calibration", "threshold"), (0.90, 0.05, 0.05)
    )
    model = rows.loc[primary == "model"]
    roles = pd.DataFrame(
        {name: primary for name in ("allocation", "baseline", "transformer")}
    )
    roles.loc[model.index, "baseline"] = _apportion(
        model, seed, FOLDS, (1 / len(FOLDS),) * len(FOLDS)
    )
    roles.loc[model.index, "transformer"] = _apportion(
        model, seed, ("train", "validation"), (8 / 9, 1 / 9)
    )
    if (
        roles.isna().any().any()
        or roles.groupby(rows.group).nunique().gt(1).any().any()
    ):
        raise ValueError("Invalid group assignments")
    return roles


def audit_partitions(sources, pairs, *, names, constraints=()):
    """Count shared values across splits using all aliases of each representative."""
    split = (
        sources.drop_duplicates("representative").set_index("representative").partition
    )
    if (
        sources.partition.isna().any()
        or set(split) != set(names)
        or not sources.representative.map(split).equals(sources.partition)
    ):
        raise ValueError("Inconsistent source allocation")
    left = pairs.left.map(split)
    right = pairs.right.map(split)
    if left.isna().any() or right.isna().any():
        raise ValueError("Unassigned similarity pair")
    result = {}
    fields = ["key", "group", "row_id", "text", "model_input"]
    if "template" in sources:
        fields.append("template")
    for a, b in combinations(names, 2):
        x = sources[sources.partition == a]
        y = sources[sources.partition == b]
        counts = {c: len(set(x[c]) & set(y[c])) for c in fields}
        counts["near"] = int(
            ((left.eq(a) & right.eq(b)) | (left.eq(b) & right.eq(a))).sum()
        )
        counts["reviewed"] = sum(
            {split.at[i], split.at[j]} == {a, b} for i, j in constraints
        )
        result[f"{a} / {b}"] = counts
    report = pd.DataFrame(result).T
    if report.to_numpy().any():
        raise ValueError(f"Cross-partition leakage: {report}")
    return report

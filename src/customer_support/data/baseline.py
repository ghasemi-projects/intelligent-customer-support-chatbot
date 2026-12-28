"""Read the frozen BANKING77 development pool and its assigned folds."""

import hashlib
from io import BytesIO
from pathlib import Path

import pandas as pd

from customer_support.data.loader import banking77_config
from customer_support.data.preparation import normalize_input
from customer_support.data.splitting import FOLDS, official_mapping

MODEL_SHA256 = "70b597c028dc5eeb46ba85aa521d6a03f3301b00a4fa957694e5e072354c5f36"


def validate_labels(rows, mapping):
    if not rows.intent.map(mapping["intent_to_id"]).equals(rows.label):
        raise ValueError("Inconsistent label mapping")


def folds(rows):
    """Return positional indices without assigning or shuffling any groups."""
    if set(rows.baseline) != set(FOLDS) or rows.group.isna().any():
        raise ValueError("Invalid frozen folds")
    if rows.groupby("group").baseline.nunique().gt(1).any():
        raise ValueError("Group leakage across folds")
    splits = []
    for name in FOLDS:
        held = rows.baseline.eq(name).to_numpy()
        train, valid = (~held).nonzero()[0], held.nonzero()[0]
        if any(set(rows.label.iloc[ix]) != set(range(77)) for ix in (train, valid)):
            raise ValueError(f"{name} missing class")
        splits.append((train, valid))
    return splits


def load_baseline(folder: Path):
    data = (folder / "model_development.parquet").read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError("Unexpected model development fingerprint")
    rows = pd.read_parquet(BytesIO(data))
    mapping = official_mapping(dict(enumerate(banking77_config()["labels"])))
    if (
        len(rows) != 8999
        or rows.isna().any().any()
        or not rows.row_id.is_unique
        or not rows.allocation.eq("model").all()
        or rows.model_input.eq("").any()
        or not rows.text.map(normalize_input).equals(rows.model_input)
        or not rows.model_input.str.casefold().is_unique
    ):
        raise ValueError("Invalid development records")
    validate_labels(rows, mapping)
    folds(rows)
    return rows, mapping

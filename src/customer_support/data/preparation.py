"""Text views and traceable consolidation."""

import re
from unicodedata import normalize

import pandas as pd

_SLOT = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")

APPROVED_ALIASES = {1290: 1246, 1724: 1710, 4595: 4594, 6965: 6910}


def normalize_input(text: str) -> str:
    """Apply the same conservative transformation at preparation and inference."""
    return " ".join(normalize("NFC", text).split())


def punctuation_key(text: str) -> str:
    """Diagnostic comparison only. Never consolidate on punctuation-stripped text."""
    return re.sub(r"\W+", " ", normalize("NFKC", text).casefold()).strip()


def mask_placeholders(text: str) -> str:
    return _SLOT.sub(" SLOT ", text)


def template_key(text: str) -> str:
    return punctuation_key(re.sub(r"\d+", " NUMBER ", mask_placeholders(text)))


def consolidate(rows: pd.DataFrame) -> pd.DataFrame:
    """Map all sources to the lowest row ID per key. Block ambiguous groups."""
    if (
        rows.row_id.isna().any()
        or not rows.row_id.is_unique
        or rows.intent.isna().any()
    ):
        raise ValueError("Expected unique source IDs and complete labels")
    groups = rows.groupby("key", dropna=False)
    conflicts = groups.intent.nunique()
    if conflicts.gt(1).any():
        raise ValueError(
            f"Conflicting intents for keys: {conflicts[conflicts > 1].index.tolist()}"
        )
    return rows.assign(representative=groups.row_id.transform("min")).sort_values(
        "row_id"
    )


def banking_key(text: str) -> str:
    return normalize_input(text).casefold()


def banking_sources(raw: pd.DataFrame, labels: dict[int, str]) -> pd.DataFrame:
    """Keep every training row and verify the complete alias map before use."""
    if raw.attrs.get("split") != "train":
        raise ValueError("Expected official training rows")
    rows = raw.rename_axis("row_id").reset_index()
    rows["model_input"] = rows.text.map(normalize_input)
    rows["key"] = rows.text.map(banking_key)
    rows["intent"] = rows.label.map(labels)
    sources = consolidate(rows)
    aliases = sources[sources.row_id != sources.representative]
    if aliases.set_index("row_id").representative.to_dict() != APPROVED_ALIASES:
        raise ValueError("Duplicate groups differ from the approved training review")
    return sources

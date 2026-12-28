"""Load raw customer support datasets from local Parquet files."""

import hashlib
import json
from pathlib import Path
from typing import Literal

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

DatasetSplit = Literal["train", "validation", "test"]

BANKING_DIR = RAW_DATA_DIR / "banking77"

CLINC150_COLUMNS = (
    "text",
    "intent",
)


def _read_parquet(
    file_path: Path,
    required_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Read a Parquet file and validate its required columns."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    dataframe = pd.read_parquet(file_path)

    missing_columns = set(required_columns) - set(dataframe.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if dataframe.empty:
        raise ValueError(f"Dataset is empty: {file_path}")

    return dataframe


def banking77_config() -> dict:
    path = PROJECT_ROOT / "configs/datasets.json"
    return json.loads(path.read_text(encoding="utf-8"))["banking77"]


def _verify(path: Path, cfg: dict) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != cfg["sha256"][path.name]:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def load_banking77_labels(data_dir: str | Path = BANKING_DIR) -> dict[int, str]:
    """Keep the original ClassLabel order."""
    cfg = banking77_config()
    path = Path(data_dir) / "labels.txt"
    names = path.read_text(encoding="utf-8").splitlines()
    if (
        names != cfg["labels"]
        or len(set(names)) != cfg["num_intents"]
        or len(names) != cfg["num_intents"]
        or any(not x.strip() for x in names)
    ):
        raise ValueError("Invalid BANKING77 label mapping")
    _verify(path, cfg)
    return dict(enumerate(names))


def load_banking77(
    split: Literal["train", "test"], data_dir: str | Path = BANKING_DIR
) -> pd.DataFrame:
    """Source identity is (revision, split, zero-based Parquet row position)."""
    if split not in ("train", "test"):
        raise ValueError(f"Unsupported BANKING77 split: {split}")
    cfg = banking77_config()
    folder = Path(data_dir)
    path = folder / f"{split}.parquet"
    rows = _read_parquet(path, tuple(cfg["columns"]))
    if list(rows.columns) != cfg["columns"] or len(rows) != cfg["splits"][split]:
        raise ValueError(f"Unexpected schema or row count in {split}")
    if (
        rows.isna().any().any()
        or not pd.api.types.is_string_dtype(rows.text)
        or rows.text.str.strip().eq("").any()
    ):
        raise ValueError(f"Missing or invalid values in {split}")
    labels = load_banking77_labels(folder)
    if not pd.api.types.is_integer_dtype(rows.label) or set(rows.label) != set(labels):
        raise ValueError(f"Invalid label IDs in {split}")
    revision = folder / "revision.txt"
    if revision.read_text(encoding="utf-8").strip() != cfg["revision"]:
        raise ValueError("BANKING77 revision mismatch")
    _verify(revision, cfg)
    _verify(path, cfg)
    rows.index = pd.RangeIndex(len(rows), name="source_row_id")
    rows.attrs.update(split=split, revision=cfg["revision"])
    return rows


def load_clinc150(
    split: DatasetSplit = "train",
    data_dir: str | Path = RAW_DATA_DIR / "clinc150",
) -> pd.DataFrame:
    """Load a specific original CLINC150 dataset split."""
    if split not in ("train", "validation", "test"):
        raise ValueError(f"Unsupported CLINC150 split: {split}")

    file_path = Path(data_dir) / f"{split}.parquet"

    return _read_parquet(
        file_path,
        CLINC150_COLUMNS,
    )


def load_clinc150_labels(
    data_dir: str | Path = RAW_DATA_DIR / "clinc150",
) -> dict[int, str]:
    """Load the mapping from CLINC150 label IDs to intent names."""
    file_path = Path(data_dir) / "labels.txt"

    if not file_path.is_file():
        raise FileNotFoundError(f"Label mapping file not found: {file_path}")

    labels = file_path.read_text(encoding="utf-8").splitlines()

    if not labels or any(not label.strip() for label in labels):
        raise ValueError("Invalid CLINC150 label mapping.")

    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate CLINC150 label names.")

    return dict(enumerate(labels))

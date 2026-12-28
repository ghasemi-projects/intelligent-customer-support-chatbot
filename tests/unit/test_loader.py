"""Unit tests for raw dataset loaders."""

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from customer_support.data import loader
from customer_support.data.loader import (
    load_banking77,
    load_banking77_labels,
    load_clinc150,
    load_clinc150_labels,
)


@pytest.fixture
def banking_dir(tmp_path: Path, monkeypatch) -> Path:
    cfg = loader.banking77_config()
    cfg["splits"] = {"train": 77, "test": 77}
    for name, lines in [
        ("labels.txt", cfg["labels"]),
        ("revision.txt", [cfg["revision"]]),
    ]:
        (tmp_path / name).write_bytes(("\n".join(lines) + "\n").encode())
    for split in cfg["splits"]:
        path = tmp_path / f"{split}.parquet"
        pd.DataFrame(
            {
                "text": [f"{split} example {i}" for i in range(77)],
                "label": list(reversed(range(77))),
            }
        ).to_parquet(path, index=False)
        cfg["sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(loader, "banking77_config", lambda: cfg)
    return tmp_path


@pytest.fixture
def clinc150_dir(tmp_path: Path) -> Path:
    dataframe = pd.DataFrame(
        {
            "text": ["What is the weather?", "Unknown request"],
            "intent": [0, 1],
        }
    )

    for split in ("train", "validation", "test"):
        dataframe.to_parquet(
            tmp_path / f"{split}.parquet",
            index=False,
        )

    (tmp_path / "labels.txt").write_text(
        "weather\noos\n",
        encoding="utf-8",
    )

    return tmp_path


@pytest.mark.parametrize("split", ["train", "test"])
def test_banking_source_order(banking_dir, split):
    rows = load_banking77(split, banking_dir)
    assert rows.attrs["split"] == split
    assert rows.attrs["revision"] == loader.banking77_config()["revision"]
    assert rows.index.name == "source_row_id"
    assert rows.index.tolist() == list(range(77))
    assert rows.label.tolist() == list(reversed(range(77)))
    assert rows.text.tolist() == [f"{split} example {i}" for i in range(77)]
    assert (
        load_banking77_labels(banking_dir)[76]
        == "wrong_exchange_rate_for_cash_withdrawal"
    )


def test_invalid_banking_split(tmp_path):
    with pytest.raises(ValueError, match="Unsupported"):
        load_banking77("validation", tmp_path)


def test_missing_banking_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_banking77("train", tmp_path)


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("missing", "Missing required columns"),
        ("empty", "Dataset is empty"),
        ("count", "row count"),
        ("blank", "invalid values"),
        ("null", "invalid values"),
        ("label", "Invalid label IDs"),
        ("type", "Invalid label IDs"),
        ("swap", "SHA-256"),
    ],
)
def test_banking_integrity(banking_dir, problem, message):
    path = banking_dir / "train.parquet"
    rows = pd.read_parquet(path)
    if problem == "missing":
        rows = rows.drop(columns="text")
    elif problem == "empty":
        rows = rows.iloc[:0]
    elif problem == "count":
        rows = rows.iloc[:-1]
    elif problem == "blank":
        rows.loc[0, "text"] = " "
    elif problem == "null":
        rows.loc[0, "text"] = None
    elif problem == "label":
        rows.loc[0, "label"] = 77
    elif problem == "type":
        rows["label"] = rows.label.astype(float)
    else:
        rows = pd.read_parquet(banking_dir / "test.parquet")
    rows.to_parquet(path, index=False)
    with pytest.raises(ValueError, match=message):
        load_banking77("train", banking_dir)


def test_swapped_mapping(banking_dir):
    path = banking_dir / "labels.txt"
    names = path.read_text().splitlines()
    names[0], names[1] = names[1], names[0]
    path.write_text("\n".join(names))
    with pytest.raises(ValueError, match="label mapping"):
        load_banking77("train", banking_dir)


def test_revision_mismatch(banking_dir):
    (banking_dir / "revision.txt").write_text("different")
    with pytest.raises(ValueError, match="revision mismatch"):
        load_banking77("test", banking_dir)


@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"],
)
def test_load_clinc150(
    clinc150_dir: Path,
    split: str,
) -> None:
    dataframe = load_clinc150(split, clinc150_dir)

    assert dataframe.shape == (2, 2)
    assert dataframe["intent"].tolist() == [0, 1]


def test_load_clinc150_invalid_split(
    clinc150_dir: Path,
) -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        load_clinc150("invalid", clinc150_dir)


def test_load_clinc150_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_clinc150("train", tmp_path)


def test_load_clinc150_missing_columns(tmp_path: Path) -> None:
    pd.DataFrame({"text": ["Unknown request"]}).to_parquet(
        tmp_path / "train.parquet", index=False
    )

    with pytest.raises(ValueError, match="Missing required columns"):
        load_clinc150("train", tmp_path)


def test_load_clinc150_labels(clinc150_dir: Path) -> None:
    labels = load_clinc150_labels(clinc150_dir)

    assert labels == {0: "weather", 1: "oos"}


def test_load_labels_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_clinc150_labels(tmp_path)


def test_load_labels_empty_file(tmp_path: Path) -> None:
    (tmp_path / "labels.txt").write_text(
        "",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid"):
        load_clinc150_labels(tmp_path)


def test_load_labels_blank_label(tmp_path: Path) -> None:
    (tmp_path / "labels.txt").write_text(
        "weather\n\noos\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid"):
        load_clinc150_labels(tmp_path)


def test_load_labels_duplicate_names(tmp_path: Path) -> None:
    (tmp_path / "labels.txt").write_text(
        "weather\nweather\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate"):
        load_clinc150_labels(tmp_path)

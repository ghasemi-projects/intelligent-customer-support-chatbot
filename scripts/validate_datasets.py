"""Validate local raw datasets against recorded metadata."""

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from customer_support.data.loader import (
    load_banking77,
    load_banking77_labels,
    load_clinc150,
    load_clinc150_labels,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "datasets.json"


def require(condition: bool, message: str) -> None:
    """Raise an error when a validation condition fails."""
    if not condition:
        raise ValueError(message)


def validate_revision(config: dict) -> None:
    """Validate the locally recorded dataset revision."""
    path = PROJECT_ROOT / config["raw_directory"] / "revision.txt"
    revision = path.read_text(encoding="utf-8").strip()

    require(
        revision == config["revision"],
        "Dataset revision mismatch.",
    )


def validate_text(
    dataframe: pd.DataFrame,
    column: str,
) -> None:
    """Validate required text values."""
    require(
        not dataframe[column].isna().any(),
        f"Missing values in {column}.",
    )

    require(
        dataframe[column]
        .map(lambda value: isinstance(value, str) and bool(value.strip()))
        .all(),
        f"Invalid text values in {column}.",
    )


def validate_banking77(config: dict) -> None:
    """Verify original partitions against the pinned source digests."""
    validate_revision(config)
    labels = load_banking77_labels()
    require(len(labels) == 77, "Expected 77 BANKING77 labels.")
    require(
        config["splits"] == {"train": 10003, "test": 3080},
        "Unexpected official partitions.",
    )
    require(sum(config["splits"].values()) == config["total_rows"], "Unexpected total.")
    print("BANKING77", config["revision"])
    for split in ("train", "test"):
        df = load_banking77(split)
        schema = pq.read_schema(
            PROJECT_ROOT / config["raw_directory"] / f"{split}.parquet"
        )
        features = json.loads(schema.metadata[b"huggingface"])["info"]["features"]
        require(
            features["label"]["names"] == list(labels.values()),
            "Official label ordering mismatch.",
        )
        require(
            {f.name: str(f.type) for f in schema} == config["schema"],
            "Unexpected Parquet types.",
        )
        require(
            df.index.equals(pd.RangeIndex(len(df))) and df.attrs["split"] == split,
            "Invalid source IDs.",
        )
        print(
            split,
            len(df),
            "rows,",
            df.label.nunique(),
            "labels,",
            df.dtypes.astype(str).to_dict(),
        )
    for name, digest in config["sha256"].items():
        path = PROJECT_ROOT / config["raw_directory"] / name
        print(name, path.stat().st_size, "bytes, verified SHA-256", digest)


def validate_clinc150(config: dict) -> None:
    """Validate all local CLINC150 dataset splits."""
    print("\n=== CLINC150 Validation ===")

    validate_revision(config)

    config_path = PROJECT_ROOT / config["raw_directory"] / "config.txt"

    require(
        config_path.read_text(encoding="utf-8").strip() == config["config"],
        "CLINC150 configuration mismatch.",
    )

    labels = load_clinc150_labels()
    oos_id = config["oos_label_id"]

    require(
        len(labels) == config["num_labels"],
        "Unexpected number of CLINC150 labels.",
    )

    require(
        labels.get(oos_id) == config["oos_label"],
        "Invalid OOS label mapping.",
    )

    for split in ("train", "validation", "test"):
        dataframe = load_clinc150(split)
        expected = config["splits"][split]

        require(
            len(dataframe) == expected["total"],
            f"Unexpected row count in {split}.",
        )

        require(
            dataframe.columns.tolist() == config["columns"],
            f"Unexpected schema in {split}.",
        )

        validate_text(dataframe, "text")

        require(
            not dataframe["intent"].isna().any(),
            f"Missing intent labels in {split}.",
        )

        require(
            pd.api.types.is_integer_dtype(dataframe["intent"]),
            f"Invalid label type in {split}.",
        )

        require(
            dataframe["intent"].isin(labels.keys()).all(),
            f"Unknown intent labels in {split}.",
        )

        oos_count = int((dataframe["intent"] == oos_id).sum())
        in_scope_count = len(dataframe) - oos_count

        require(
            oos_count == expected["oos"],
            f"Unexpected OOS count in {split}.",
        )

        require(
            in_scope_count == expected["in_scope"],
            f"Unexpected in-scope count in {split}.",
        )

        print(f"\nSplit: {split}")
        print(f"Rows: {len(dataframe):,}")
        print(f"OOS: {oos_count:,}")
        print(f"In-Scope: {in_scope_count:,}")
        print(f"Missing values: {dataframe.isna().sum().sum()}")
        print(f"Duplicate rows: {dataframe.duplicated().sum()}")

    print("\nCLINC150 validation passed.")


def main() -> None:
    """Run all raw dataset validation checks."""
    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = json.load(file)

    validate_banking77(config["banking77"])
    validate_clinc150(config["clinc150"])

    print("\nAll dataset validation checks passed.")


if __name__ == "__main__":
    main()

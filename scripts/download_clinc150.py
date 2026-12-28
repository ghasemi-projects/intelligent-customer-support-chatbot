"""Download and validate the pinned CLINC150 dataset."""

import json
from pathlib import Path

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "datasets.json"


def main() -> None:
    """Download CLINC150 using the recorded dataset configuration."""
    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = json.load(file)["clinc150"]

    dataset_id = config["dataset_id"]
    dataset_config = config["config"]
    revision = config["revision"]
    output_dir = PROJECT_ROOT / config["raw_directory"]

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Dataset: {dataset_id}")
    print(f"Configuration: {dataset_config}")
    print(f"Revision: {revision}")

    dataset = load_dataset(
        dataset_id,
        dataset_config,
        revision=revision,
    )

    expected_splits = config["splits"]

    if set(dataset.keys()) != set(expected_splits.keys()):
        raise ValueError("Unexpected dataset splits.")

    label_names = dataset["train"].features["intent"].names

    if len(label_names) != config["num_labels"]:
        raise ValueError("Unexpected number of intent labels.")

    oos_id = label_names.index(config["oos_label"])

    if oos_id != config["oos_label_id"]:
        raise ValueError("Unexpected OOS label ID.")

    for split_name, split_data in dataset.items():
        expected = expected_splits[split_name]

        if len(split_data) != expected["total"]:
            raise ValueError(f"Unexpected row count for {split_name}.")

        if split_data.column_names != config["columns"]:
            raise ValueError(f"Unexpected columns for {split_name}.")

        if split_data.features["intent"].names != label_names:
            raise ValueError(f"Inconsistent label mapping for {split_name}.")

        oos_count = sum(label == oos_id for label in split_data["intent"])
        in_scope_count = len(split_data) - oos_count

        if oos_count != expected["oos"]:
            raise ValueError(f"Unexpected OOS count for {split_name}.")

        if in_scope_count != expected["in_scope"]:
            raise ValueError(f"Unexpected in-scope count for {split_name}.")

    for split_name, split_data in dataset.items():
        output_path = output_dir / f"{split_name}.parquet"

        split_data.to_parquet(str(output_path))

        print(f"\nSplit: {split_name}")
        print(f"Rows: {len(split_data):,}")
        print(f"Columns: {split_data.column_names}")
        print(f"Saved to: {output_path}")

    (output_dir / "labels.txt").write_text(
        "\n".join(label_names) + "\n",
        encoding="utf-8",
    )

    (output_dir / "revision.txt").write_text(
        revision + "\n",
        encoding="utf-8",
    )

    (output_dir / "config.txt").write_text(
        dataset_config + "\n",
        encoding="utf-8",
    )

    print(f"\nTotal labels: {len(label_names)}")
    print(f"OOS label ID: {oos_id}")
    print("\nDataset downloaded and validated successfully.")


if __name__ == "__main__":
    main()

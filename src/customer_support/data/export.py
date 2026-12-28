"""Write verified Parquet files and reproducibility metadata."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from customer_support.data.loader import (
    BANKING_DIR,
    banking77_config,
    load_banking77_labels,
)
from customer_support.data.preparation import APPROVED_ALIASES, normalize_input
from customer_support.data.splitting import FOLDS, development_roles, official_mapping

FROZEN = "7790ba5febf8d78599a93bff108f9c5d4b3f2c917a2e3be11897542079055824"
COUNTS = {
    "model_development": 8999,
    "transformer_train": 7999,
    "transformer_validation": 1000,
    "calibration": 500,
    "threshold": 500,
    "source_map": 10003,
    "test": 3080,
}


def export_prepared(folder, frames, mappings, metadata):
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, frame in frames.items():
        path = folder / f"{name}.parquet"
        frame.to_parquet(path, index=False, engine="pyarrow")
        pd.testing.assert_frame_equal(
            pd.read_parquet(path), frame.reset_index(drop=True)
        )
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name, obj in [
        ("labels", mappings),
        ("metadata", dict(metadata, sha256=hashes)),
    ]:
        path = folder / f"{name}.json"
        path.write_text(
            json.dumps(obj, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        if json.loads(path.read_text(encoding="utf-8")) != obj:
            raise ValueError(f"Metadata mismatch: {name}")
    return hashes


def assignment_digest(rows):
    fields = ["group", "allocation", "baseline", "transformer"]
    content = rows[fields].sort_index().to_csv(lineterminator="\n").encode()
    return hashlib.sha256(content).hexdigest()


def verify_files(folder: Path):
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    for name, digest in list(meta["sha256"].items()) + list(
        meta.get("oos", {}).get("sha256", {}).items()
    ):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Fingerprint mismatch: {name}")
    return meta


def export_banking(folder, dev, sources, roles):
    """Keep fold assignments on each retained example and a separate original-row map."""
    cfg = banking77_config()
    rows = dev[["text", "model_input", "label", "intent", "group"]].join(roles)
    if assignment_digest(rows) != FROZEN:
        raise ValueError("Frozen BANKING77 allocation changed")
    mapping = official_mapping(load_banking77_labels())
    frames = {}
    for name, field, value in [
        ("model_development", "allocation", "model"),
        ("calibration", "allocation", "calibration"),
        ("threshold", "allocation", "threshold"),
        ("transformer_train", "transformer", "train"),
        ("transformer_validation", "transformer", "validation"),
    ]:
        frames[name] = rows[rows[field] == value].reset_index()
    frames["source_map"] = sources[["row_id", "representative", "label", "text"]].merge(
        rows[["group", "allocation", "baseline", "transformer"]],
        left_on="representative",
        right_index=True,
        validate="many_to_one",
        how="left",
    )
    meta = {
        "dataset": cfg["dataset_id"],
        "revision": cfg["revision"],
        "config": cfg["config"],
        "license": cfg["license"],
        "source": cfg["source"],
        "raw_sha256": cfg["sha256"],
        "seed": 42,
        "counts": COUNTS,
        "assignment_sha256": FROZEN,
        "assignment_fields": [
            "row_id",
            "group",
            "allocation",
            "baseline",
            "transformer",
        ],
        "input": "model_input",
        "normalization": "NFC and whitespace collapse, casefold only for comparison",
        "grouping": {
            "ngram": 5,
            "jaccard": 0.75,
            "constraint": [2002, 3160],
            "id": "minimum representative ID",
        },
        "allocation": {
            "model": 0.90,
            "calibration": 0.05,
            "threshold": 0.05,
            "baseline_validation_folds": list(FOLDS),
            "transformer_train_fraction_of_model": "8/9",
        },
        "test": "Locked original Parquet. Source ID is zero-based row position. Apply normalization only at inference.",
    }
    hashes = export_prepared(folder, frames, mapping, meta)
    test = (BANKING_DIR / "test.parquet").read_bytes()
    if hashlib.sha256(test).hexdigest() != cfg["sha256"]["test.parquet"]:
        raise ValueError("Raw test digest mismatch")
    (folder / "test.parquet").write_bytes(test)
    hashes.update(
        {
            "test.parquet": cfg["sha256"]["test.parquet"],
            "labels.json": hashlib.sha256(
                (folder / "labels.json").read_bytes()
            ).hexdigest(),
        }
    )
    meta["sha256"] = hashes
    (folder / "metadata.json").write_text(
        json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


def validate_banking_export(folder, raw):
    """Reload all development partitions. Only inspect the locked test footer and hash."""
    meta = verify_files(folder)
    cfg = banking77_config()
    expected = {f"{k}.parquet" for k in COUNTS} | {"labels.json"}
    if (
        set(meta["sha256"]) != expected
        or meta["counts"] != COUNTS
        or meta["revision"] != cfg["revision"]
        or meta["assignment_sha256"] != FROZEN
    ):
        raise ValueError("Unexpected export metadata")
    mapping = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    if mapping != official_mapping(load_banking77_labels()):
        raise ValueError("Label ordering changed")
    test = pq.ParquetFile(folder / "test.parquet")
    if (
        test.metadata.num_rows != COUNTS["test"]
        or meta["sha256"]["test.parquet"] != cfg["sha256"]["test.parquet"]
        or {f.name: str(f.type) for f in test.schema_arrow} != cfg["schema"]
    ):
        raise ValueError("Locked partition changed")
    frames = {
        k: pd.read_parquet(folder / f"{k}.parquet") for k in COUNTS if k != "test"
    }
    for k, frame in frames.items():
        if (
            len(frame) != COUNTS[k]
            or frame.isna().any().any()
            or not frame.row_id.is_unique
        ):
            raise ValueError(f"Invalid exported rows: {k}")
    rows = (
        pd.concat(
            [frames[k] for k in ("model_development", "calibration", "threshold")]
        )
        .set_index("row_id")
        .sort_index()
    )
    if not rows.index.is_unique:
        raise ValueError("Duplicate row_id across development partitions")
    if assignment_digest(rows) != FROZEN or not rows.intent.map(
        mapping["intent_to_id"]
    ).equals(rows.label):
        raise ValueError("Invalid assignments or labels")
    pd.testing.assert_frame_equal(
        rows[["allocation", "baseline", "transformer"]],
        development_roles(rows, seed=meta["seed"]),
    )
    for split in ("train", "validation"):
        pd.testing.assert_frame_equal(
            frames["transformer_" + split],
            rows[rows.transformer == split].reset_index(),
        )
    source = frames["source_map"].set_index("row_id").sort_index()
    aliases = source.loc[source.representative.ne(source.index), "representative"]
    if aliases.to_dict() != APPROVED_ALIASES or not rows.text.map(
        normalize_input
    ).equals(rows.model_input):
        raise ValueError("Invalid source aliases or model inputs")
    for k, target in [
        ("model_development", "model"),
        ("calibration", "calibration"),
        ("threshold", "threshold"),
    ]:
        if not frames[k].allocation.eq(target).all():
            raise ValueError(f"Incorrect partition: {k}")
    pd.testing.assert_frame_equal(source[["text", "label"]], raw.rename_axis("row_id"))
    pd.testing.assert_frame_equal(
        rows[["text", "label"]], source.loc[rows.index, ["text", "label"]]
    )
    for field in ("group", "label", "allocation", "baseline", "transformer"):
        if not source.representative.map(rows[field]).equals(source[field]):
            raise ValueError(f"Broken source trace: {field}")
    return rows, source.reset_index()


EDA_SHA = "aa9bcbf58d760d7664531b2c7465ef65d38282678ba66730d7b6dad9e68a6004"
REVIEW_SHA = "a2a115e71ab13d3e9db8f5d0e48f0406ff14502adb6a3eaece2444031d715573"
OOS_SPLITS = {"development": "train", "evaluation": "validation"}
OOS_COUNTS = {"development": 837, "evaluation": 212}
OOS_SHA = {
    "development": "9d255bca3063b2f88d73c6cdecc43a3a168d9d1f43c15ef1d117920a9df300c7",
    "evaluation": "e0ca40082b2bfe3c3d1bfa9d38ad9e02bfa1ff176e1602a7d0ce73139db26b62",
}
OOS_FIELDS = ["source_id", "revision", "text", "intent", "review_group", "category"]
OOS_COLUMNS = OOS_FIELDS + ["original_intent", "split"]


def oos_digest(frame):
    data = frame[OOS_FIELDS].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(data.encode()).hexdigest()


def check_oos(parts, screen):
    """Match the frozen selection to the freshly rebuilt joint similarity graph."""
    if set(parts) != set(OOS_SPLITS):
        raise ValueError("Missing OOS partition")
    for role, split in OOS_SPLITS.items():
        frame = parts[role]
        if (
            list(frame) != OOS_COLUMNS
            or len(frame) != OOS_COUNTS[role]
            or frame.isna().any().any()
            or not frame.split.eq(split).all()
            or oos_digest(frame) != OOS_SHA[role]
        ):
            raise ValueError(f"Changed OOS selection: {role}")
    rows = pd.concat(parts.values(), ignore_index=True)
    identity = ["split", "source_id"]
    fields = [k for k in OOS_COLUMNS if k not in identity + ["category"]]
    selected = rows.set_index(identity)
    source = screen.set_index(identity).loc[selected.index]
    pd.testing.assert_frame_equal(selected[fields], source[fields])
    flags = [
        "exact_bank",
        "normalized_bank",
        "near_bank",
        "bank_component",
        "shared_component",
    ]
    if (
        not selected.index.is_unique
        or source[flags].any().any()
        or any(not source[k].is_unique for k in ("text", "key", "review_group"))
    ):
        raise ValueError("OOS leakage or duplicate")


def oos_metadata(parts, cfg):
    return {
        "dataset": cfg["dataset_id"],
        "revision": cfg["revision"],
        "config": cfg["config"],
        "eda_sha256": EDA_SHA,
        "review_sha256": REVIEW_SHA,
        "source_splits": OOS_SPLITS,
        "counts": OOS_COUNTS,
        "selection_sha256": OOS_SHA,
        "selection_fields": OOS_FIELDS,
        "serialization": "CSV header, UTF-8, LF, review order, no index",
        "categories": {
            k: v.category.value_counts().to_dict() for k, v in parts.items()
        },
        "review": "Seed 42 screening and AI-assisted scope review. Exclude ambiguous requests and shared or BANKING77-connected components. CLINC intent IDs are provenance only.",
        "limitations": "No independent human adjudication. Small evaluation set, shared intent families and selected topic coverage. Character similarity misses paraphrases.",
    }


def manifest_parts(path, screen, cfg):
    """Resolve approved split-local IDs against the rebuilt CLINC/BANKING77 graph."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    identities = manifest.pop("source_ids")
    if manifest != {
        "dataset": cfg["dataset_id"],
        "config": cfg["config"],
        "revision": cfg["revision"],
        "banking77_revision": banking77_config()["revision"],
        "selection_sha256": OOS_SHA,
    } or set(identities) != set(OOS_SPLITS.values()):
        raise ValueError("Unexpected OOS manifest or source revision")
    parts = {}
    for role, split in OOS_SPLITS.items():
        source = screen[screen.split == split].set_index("source_id", drop=False)
        categories = {}
        for category, ids in identities[split].items():
            if category not in {"distant", "lexical", "adjacent"} or not isinstance(
                ids, list
            ):
                raise ValueError("Invalid OOS category or ID list")
            for row in ids:
                if type(row) is not int or row in categories or row not in source.index:
                    raise ValueError("Duplicate or unknown OOS source ID")
                categories[row] = category
        frame = source.loc[sorted(categories), OOS_COLUMNS].reset_index(drop=True)
        frame["category"] = frame.source_id.map(categories)
        parts[role] = frame
    check_oos(parts, screen)
    return parts


def export_oos(folder, manifest_path, screen, cfg):
    parts = manifest_parts(manifest_path, screen, cfg)
    meta = verify_files(folder)
    details = oos_metadata(parts, cfg)
    hashes = {}
    for role, frame in parts.items():
        path = folder / f"oos_{role}.parquet"
        frame.to_parquet(path, index=False, engine="pyarrow")
        pd.testing.assert_frame_equal(frame, pd.read_parquet(path))
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    meta["oos"] = dict(details, sha256=hashes)
    (folder / "metadata.json").write_text(
        json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


def validate_oos_export(folder, screen, cfg):
    details = verify_files(folder)["oos"]
    parts = {k: pd.read_parquet(folder / f"oos_{k}.parquet") for k in OOS_SPLITS}
    check_oos(parts, screen)
    expected = oos_metadata(parts, cfg)
    if set(details["sha256"]) != {f"oos_{k}.parquet" for k in parts} or details != dict(
        expected, sha256=details["sha256"]
    ):
        raise ValueError("Invalid OOS metadata")
    return parts

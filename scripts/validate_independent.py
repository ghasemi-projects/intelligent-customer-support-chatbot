"""Validate blind-reviewed evaluation requests without loading a classifier."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from customer_support.data.export import FROZEN, OOS_SHA, oos_digest, verify_files
from customer_support.data.grouping import similar_pairs
from customer_support.data.loader import (
    PROJECT_ROOT,
    RAW_DATA_DIR,
    banking77_config,
    load_banking77,
    load_clinc150,
)
from customer_support.data.preparation import banking_key

TEMPLATE = PROJECT_ROOT / "reports/independent_evaluation_template.csv"
COLUMNS = [
    "id",
    "intent",
    "category",
    "request",
    "provenance",
    "author",
    "reviewer",
    "review_label",
    "notes",
]
OOS = {"distant": 15, "lexical": 15, "adjacent": 16}
THRESHOLD = 0.75


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(frame, blank=False):
    labels = banking77_config()["labels"]
    targets = [
        (f"B{i:02d}-{j}", label, "bank")
        for i, label in enumerate(labels)
        for j in (1, 2)
    ]
    targets += [
        (f"O{category[0].upper()}-{i:02d}", "oos", category)
        for category, n in OOS.items()
        for i in range(1, n + 1)
    ]
    if (
        len(labels) != 77
        or len(set(labels)) != 77
        or frame.columns.tolist() != COLUMNS
        or sorted(frame.iloc[:, :3].itertuples(index=False, name=None))
        != sorted(targets)
    ):
        raise ValueError("Invalid schema, IDs, labels or quotas")
    if blank:
        if frame.iloc[:, 3:].ne("").any().any():
            raise ValueError("Expected an empty template")
        return
    for row in frame.itertuples(index=False):
        expected = row.intent if row.category == "bank" else row.category
        if (
            not any(c.isalnum() for c in row.request)
            or row.provenance not in {"human", "ai_assisted", "generated"}
            or not row.author.strip()
            or not row.reviewer.strip()
            or banking_key(row.author) == banking_key(row.reviewer)
            or row.review_label != expected
            or (
                (row.provenance != "human" or row.category != "bank")
                and not row.notes.strip()
            )
        ):
            raise ValueError(
                f"{row.id}: incomplete authorship, justification or independent review"
            )


def references():
    folder = PROJECT_ROOT / "data/processed/banking77"
    meta = verify_files(folder)
    if (
        meta["assignment_sha256"] != FROZEN
        or meta["oos"]["selection_sha256"] != OOS_SHA
    ):
        raise ValueError("Frozen partition metadata changed")
    for role in ("train", "test"):
        yield f"banking77/{role}", load_banking77(role).text
    for role in (
        "model_development",
        "transformer_train",
        "transformer_validation",
        "calibration",
        "threshold",
        "test",
    ):
        yield role, pd.read_parquet(folder / f"{role}.parquet", columns=["text"]).text
    for role, expected in OOS_SHA.items():
        rows = pd.read_parquet(folder / f"oos_{role}.parquet")
        if oos_digest(rows) != expected:
            raise ValueError("Frozen OOS selection changed")
        yield f"oos_{role}", rows.text
    if (RAW_DATA_DIR / "clinc150/revision.txt").read_text().strip() != meta["oos"][
        "revision"
    ]:
        raise ValueError("Unexpected CLINC150 revision")
    for role in ("train", "validation", "test"):
        yield f"clinc150/{role}", load_clinc150(role).text


def overlaps(requests, partitions):
    """Expand distinct-key matches back to partition-local row positions."""
    groups = defaultdict(list)
    for uid, text in requests.items():
        groups[banking_key(text)].append((uid, text))
    candidates = set(groups)
    for source, texts in partitions:
        for i, text in enumerate(texts):
            groups[banking_key(text)].append((f"{source}:{i}", text))
    for key in sorted(candidates):
        members = groups[key]
        for i, (uid, text) in enumerate(members):
            if ":" in uid:
                break
            for other, value in members[i + 1 :]:
                yield uid, other, "exact" if value == text else "normalized", 1.0
    keys = pd.Series(sorted(groups))
    for left, right, score in similar_pairs(keys, THRESHOLD).itertuples(
        index=False, name=None
    ):
        a, b = keys[left], keys[right]
        if a not in candidates and b not in candidates:
            continue
        for uid, _ in groups[a]:
            for other, _ in groups[b]:
                if ":" not in uid:
                    yield uid, other, "near", score
                elif ":" not in other:
                    yield other, uid, "near", score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    path = args.csv or TEMPLATE
    original = digest(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header, *rows = csv.reader(stream, strict=True)
    if header != COLUMNS or any(len(row) != len(COLUMNS) for row in rows):
        raise ValueError("Invalid CSV header or row width")
    frame = pd.DataFrame(rows, columns=header)
    validate(frame, blank=args.csv is None)
    if args.csv is None:
        if args.freeze:
            parser.error("A completed CSV is required")
        print("Blank template verified. No request or reference data screened.")
        return
    fingerprints = {}

    def tracked():
        for name, texts in references():
            fingerprints[name] = hashlib.sha256(
                json.dumps(list(texts)).encode()
            ).hexdigest()
            yield name, texts

    hits = list(overlaps(frame.set_index("id").request, tracked()))
    for hit in hits:
        print(*hit)
    if hits:
        raise ValueError(
            f"{len(hits)} duplicate links. Replace affected candidates before freezing."
        )
    if original != digest(path):
        raise ValueError("Input changed during verification")
    record = dict(
        csv_sha256=original,
        rows=len(frame),
        provenance=Counter(frame.provenance),
        labels=banking77_config()["labels"],
        oos=OOS,
        reference_sha256=fingerprints,
        jaccard=THRESHOLD,
        validator_sha256=digest(Path(__file__)),
    )
    print(original, record["provenance"])
    if args.freeze:
        with path.with_suffix(".manifest.json").open("x", encoding="utf-8") as file:
            json.dump(record, file, indent=2)


if __name__ == "__main__":
    main()

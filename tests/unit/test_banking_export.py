"""Frozen assignments, split isolation and reload safeguards."""

import hashlib
import json

import pandas as pd
import pyarrow as pa
import pytest

from customer_support.data import export
from customer_support.data.oos_review import review_candidates
from customer_support.data.splitting import development_roles


def test_banking_roundtrip_and_tamper_detection(tmp_path, monkeypatch):
    labels = {i: f"Topic-{i}" for i in range(77)}
    raw = pd.DataFrame(
        {"text": [f"Request {i}" for i in range(1540)], "label": list(labels) * 20}
    )
    dev = raw.rename_axis("row_id").assign(
        group=raw.index, intent=raw.label.map(labels), model_input=raw.text
    )
    roles = development_roles(dev)
    sources = dev.reset_index().assign(representative=dev.index)
    digest = export.assignment_digest(dev.join(roles))
    test = tmp_path / "test.parquet"
    schema = pa.schema([("text", pa.string()), ("label", pa.int64())])
    raw.iloc[:77].to_parquet(test, index=False, schema=schema)
    cfg = {
        "dataset_id": "fixture",
        "revision": "revision",
        "config": "default",
        "license": "test",
        "source": "fixture",
        "sha256": {"test.parquet": hashlib.sha256(test.read_bytes()).hexdigest()},
        "schema": {"text": "string", "label": "int64"},
    }
    monkeypatch.setattr(export, "BANKING_DIR", tmp_path)
    monkeypatch.setattr(export, "banking77_config", lambda: cfg)
    monkeypatch.setattr(export, "load_banking77_labels", lambda: labels)
    monkeypatch.setattr(export, "APPROVED_ALIASES", {})
    monkeypatch.setattr(export, "FROZEN", digest)
    monkeypatch.setattr(
        export,
        "COUNTS",
        dict(
            model_development=1386,
            transformer_train=1232,
            transformer_validation=154,
            calibration=77,
            threshold=77,
            source_map=1540,
            test=77,
        ),
    )
    folder = tmp_path / "processed"
    export.export_banking(folder, dev, sources, roles)
    loaded, trace = export.validate_banking_export(folder, raw)
    pd.testing.assert_frame_equal(loaded[roles.columns], roles)
    assert trace.representative.tolist() == list(raw.index)
    assert test.read_bytes() == (folder / "test.parquet").read_bytes()
    with pytest.raises(ValueError, match="Frozen"):
        export.export_banking(folder, dev, sources, roles.assign(allocation="model"))
    (folder / "labels.json").write_text("{}")
    with pytest.raises(ValueError, match="Fingerprint"):
        export.validate_banking_export(folder, raw)


def test_review_quarantine_and_domain_boundaries():
    frames = {
        "train": pd.DataFrame(
            {
                "text": [
                    "Clouds",
                    "clear sky",
                    "Rain",
                    "abcdefgh",
                    "cancel my reservation",
                    "my credit card",
                    "unknown",
                    "where is it",
                    "Fog",
                    "Fog",
                ],
                "intent": [0, 0, 0, 0, 1, 2, 3, 4, 0, 0],
            }
        ),
        "validation": pd.DataFrame(
            {
                "text": ["RAIN", "cancel my transfer", "find my luggage"],
                "intent": [0, 1, 5],
            }
        ),
    }
    bank = pd.DataFrame({"text": ["Clouds", " CLEAR sky ", "abcdefghi"]})
    labels = {
        0: "weather",
        1: "cancel_reservation",
        2: "card_declined",
        3: "oos",
        4: "order_status",
        5: "lost_luggage",
    }
    review = review_candidates(frames, labels, bank, "revision")
    assert (
        review.at[0, "exact_bank"]
        and review.at[1, "normalized_bank"]
        and review.at[3, "near_bank"]
    )
    assert review.loc[[2, 10], "shared_component"].all()
    assert review[review.decision == "propose"].text.tolist() == [
        "cancel my reservation",
        "Fog",
        "find my luggage",
    ]
    pd.testing.assert_frame_equal(
        review, review_candidates(frames, labels, bank, "revision")
    )
    with pytest.raises(ValueError):
        review_candidates({**frames, "test": frames["train"]}, labels, bank, "revision")


@pytest.fixture
def oos_files(tmp_path, monkeypatch):
    screen = review_candidates(
        {
            "train": pd.DataFrame({"text": ["play music"], "intent": [0]}),
            "validation": pd.DataFrame({"text": ["roll dice"], "intent": [1]}),
        },
        {0: "play_music", 1: "roll_dice"},
        pd.DataFrame({"text": ["card delivery"]}),
        "fixture",
    )
    review = screen.assign(role=["development", "evaluation"], decision="accepted")
    path = tmp_path / "manifest.json"
    monkeypatch.setattr(export, "OOS_COUNTS", dict.fromkeys(export.OOS_SPLITS, 1))
    monkeypatch.setattr(
        export, "OOS_SHA", {k: export.oos_digest(g) for k, g in review.groupby("role")}
    )
    (tmp_path / "metadata.json").write_text('{"sha256": {}}')
    cfg = dict(dataset_id="clinc", revision="fixture", config="plus")
    manifest = {
        "dataset": "clinc",
        "config": "plus",
        "revision": "fixture",
        "banking77_revision": export.banking77_config()["revision"],
        "selection_sha256": export.OOS_SHA,
        "source_ids": {k: {"distant": [0]} for k in ("train", "validation")},
    }
    path.write_text(json.dumps(manifest))
    export.export_oos(tmp_path, path, screen, cfg)
    return screen, cfg


def test_oos_round_trip_and_integrity(tmp_path, oos_files):
    screen, cfg = oos_files
    parts = export.validate_oos_export(tmp_path, screen, cfg)
    assert parts["evaluation"].split.tolist() == ["validation"]
    assert parts["development"].source_id.tolist() == [0]
    assert "label" not in parts["development"]
    changed = screen.assign(original_intent="wrong")
    with pytest.raises(AssertionError):
        export.validate_oos_export(tmp_path, changed, cfg)
    (tmp_path / "oos_evaluation.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Fingerprint"):
        export.validate_oos_export(tmp_path, screen, cfg)


@pytest.mark.parametrize(
    "flag",
    [
        "exact_bank",
        "normalized_bank",
        "near_bank",
        "shared_component",
        "bank_component",
    ],
)
def test_oos_overlap_rejected(tmp_path, oos_files, flag):
    screen, cfg = oos_files
    screen.loc[0, flag] = True
    with pytest.raises(ValueError, match="leakage"):
        export.validate_oos_export(tmp_path, screen, cfg)


def test_oos_selection_lock(tmp_path, oos_files):
    screen, cfg = oos_files
    parts = export.validate_oos_export(tmp_path, screen, cfg)
    parts["evaluation"].loc[0, "category"] = "adjacent"
    with pytest.raises(ValueError, match="selection"):
        export.check_oos(parts, screen)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["source_ids"]["train"] = {"adjacent": [0]}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="selection"):
        export.export_oos(tmp_path, path, screen, cfg)


def test_manifest_identity_and_revision(tmp_path, oos_files):
    screen, cfg = oos_files
    path = tmp_path / "manifest.json"
    with pytest.raises(ValueError, match="revision"):
        export.manifest_parts(path, screen, dict(cfg, revision="wrong"))
    manifest = json.loads(path.read_text())
    for ids in ([0, 0], [1], [False]):
        manifest["source_ids"]["train"]["distant"] = ids
        path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="source ID"):
            export.manifest_parts(path, screen, cfg)


def test_export_roundtrip(tmp_path):
    frames = {"sample": pd.DataFrame({"row_id": [4, 8], "text": ["a", "b"]})}
    hashes = export.export_prepared(tmp_path, frames, {}, {"seed": 42})
    assert export.export_prepared(tmp_path, frames, {}, {"seed": 42}) == hashes
    assert json.loads((tmp_path / "metadata.json").read_text())["sha256"] == hashes
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "sample.parquet"), frames["sample"]
    )


def test_selection_quarantines_shared_keys():
    train = pd.DataFrame(
        {
            "intent": [42, 42, 5, 5, 5, 5, 84],
            "text": [
                "arithmetic",
                "contact",
                "sunny",
                "rain",
                "snow",
                "refund",
                "status",
            ],
        },
        index=[15001, 15023, 2, 3, 4, 5, 6],
    )
    out = review_candidates(
        {"train": train, "validation": train.iloc[[3]]},
        {42: "oos", 5: "weather", 84: "order_status"},
        pd.DataFrame({"text": ["snow"]}),
        "fixture",
    )
    assert out[out.decision == "propose"].source_id.tolist() == [15001, 2]
    assert out.shared_component.sum() == 2
    assert not out.loc[out.split == "validation", "decision"].eq("propose").any()

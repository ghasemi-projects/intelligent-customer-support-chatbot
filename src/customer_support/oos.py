"""Development-only maximum softmax confidence gate for BANKING77."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from customer_support import calibration as cal
from customer_support.data.export import FROZEN, OOS_SHA, oos_digest
from customer_support.data.preparation import normalize_input
from customer_support.transformer import label_config

OUT = cal.PROJECT_ROOT / "artifacts/oos"
# Keep the original MSP and energy comparison bound to its own classifier.
COMPARISON_CONFIG = cal.CONFIG.with_name("distilbert_deployment.json")
TEMPERATURE = cal.PROJECT_ROOT / "artifacts/calibration/temperature.json"
HASHES = {
    "threshold.parquet": "067e1dd59e4afed67bd2e4e14a6d248c6bd15c68b9573fe15e2412a957af280d",
    "oos_development.parquet": "821928bbfd2d2e6545d9804cbbc5dc238f17a51ed65ddde5f0d6c803831918d6",
}


def development():
    directory = cal.DATA.parent
    meta = cal.read(directory / "metadata.json")
    if meta["assignment_sha256"] != FROZEN:
        raise ValueError("Unexpected group allocation")
    frames = []
    for name, digest in HASHES.items():
        path = directory / name
        recorded = meta if name == "threshold.parquet" else meta["oos"]
        if recorded["sha256"][name] != digest or cal.sha(path) != digest:
            raise ValueError(f"Unexpected fingerprint for {name}")
        frames.append(pd.read_parquet(path))
    bank, other = frames
    if (
        len(bank) != 500
        or bank.isna().any().any()
        or not bank.row_id.is_unique
        or not bank[["allocation", "baseline", "transformer"]]
        .eq("threshold")
        .all()
        .all()
        or set(bank.label) != set(range(77))
        or not bank.intent.map(label_config()["label2id"]).equals(bank.label)
        or not bank.text.map(normalize_input).equals(bank.model_input)
    ):
        raise ValueError("Invalid threshold partition")
    if (
        len(other) != 837
        or other.isna().any().any()
        or not other.source_id.is_unique
        or not other.review_group.is_unique
        or not other.split.eq("train").all()
        or not other.revision.eq(meta["oos"]["revision"]).all()
        or other.category.value_counts().to_dict()
        != meta["oos"]["categories"]["development"]
        or oos_digest(other) != OOS_SHA["development"]
        or other[["intent", "original_intent"]].drop_duplicates().shape[0]
        != other.intent.nunique()
        or other.intent.nunique() != other.original_intent.nunique()
    ):
        raise ValueError("Invalid OOS development selection")
    bank = bank.rename(
        columns={"row_id": "source_id", "intent": "original_intent"}
    ).assign(category="in_scope", split="threshold")
    other = other.rename(columns={"review_group": "group"}).assign(label=-1)
    columns = [
        "source_id",
        "split",
        "group",
        "original_intent",
        "category",
        "label",
        "text",
    ]
    rows = pd.concat([bank[columns], other[columns]], ignore_index=True)
    if not rows.text.map(normalize_input).str.casefold().is_unique:
        raise ValueError("Duplicate development inputs")
    return rows


def frozen_settings():
    config = cal.read(COMPARISON_CONFIG)
    fit = cal.read(TEMPERATURE)
    if (
        config != fit["deployment"]
        or cal.sha(COMPARISON_CONFIG) != fit["config_sha256"]
        or fit["temperature"] != 1.0264583448273876
        or fit["assignment_sha256"] != FROZEN
        or not fit["optimizer"]["success"]
    ):
        raise ValueError("Unexpected deployment or temperature")
    return config, fit["temperature"]


def score_requests():
    config, _ = frozen_settings()
    rows = development()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "logits.npy").exists():
        raise FileExistsError("Saved logits already exist")
    logits = cal.infer(rows, config)
    np.save(OUT / "logits.npy", logits)
    provenance = dict(
        data=HASHES,
        model=config["sha256"]["model.onnx"],
        config=cal.sha(COMPARISON_CONFIG),
        temperature=cal.sha(TEMPERATURE),
        logits=cal.sha(OUT / "logits.npy"),
    )
    (OUT / "inputs.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print("Saved", logits.shape, "batch-one logits", flush=True)


def decide(logits, threshold, temperature):
    """Route standalone requests only. Slot replies remain with the dialogue manager."""
    x = np.asarray(logits, dtype=np.float64)
    if x.shape != (77,) or not 0 <= threshold <= 1:
        raise ValueError("Expected 77 logits and a probability threshold")
    p = cal.probabilities(x[None, :], temperature)[0]
    index = int(p.argmax())
    confidence = float(p[index])
    accepted = confidence >= threshold
    return dict(
        accepted=accepted,
        confidence=confidence,
        intent=label_config()["id2label"][index] if accepted else None,
        fallback=None if accepted else "uncertain_or_out_of_scope",
    )


def sweep(confidence, is_oos, correct):
    """Evaluate every distinct rejection set, including tied confidence values."""
    confidence = np.asarray(confidence, dtype=np.float64)
    is_oos = np.asarray(is_oos, dtype=bool)
    correct = np.asarray(correct, dtype=bool) & ~is_oos
    if (
        not np.all((confidence >= 0) & (confidence <= 1))
        or not is_oos.any()
        or is_oos.all()
    ):
        raise ValueError("Expected both groups and valid confidence scores")
    order = np.argsort(confidence)
    sorted_scores = confidence[order]
    thresholds = np.unique(np.r_[0.0, np.nextafter(sorted_scores, 1.0), 1.0])
    rejected = np.searchsorted(sorted_scores, thresholds, side="left")

    def cumulative(values):
        return np.r_[0, values[order].cumsum()][rejected]

    positives = int(is_oos.sum())
    negatives = len(is_oos) - positives
    tp = cumulative(is_oos)
    fp = rejected - tp
    tn = negatives - fp
    fn = positives - tp
    hits = correct.sum() - cumulative(correct)
    return pd.DataFrame(
        dict(
            threshold=thresholds,
            tp=tp,
            fp=fp,
            tn=tn,
            fn=fn,
            precision=tp / np.maximum(rejected, 1),
            recall=tp / positives,
            f1=2 * tp / (positives + rejected),
            acceptance=tn / negatives,
            false_rejection=fp / negatives,
            false_acceptance=fn / positives,
            accepted_intent_accuracy=np.divide(
                hits, tn, out=np.full(len(tn), np.nan), where=tn > 0
            ),
            coverage=(tn + fn) / len(is_oos),
        )
    )


def select(table):
    feasible = table.loc[table.acceptance >= 0.9]
    return (
        feasible.sort_values(
            ["f1", "acceptance", "threshold"], ascending=[False, False, True]
        )
        .head(1)
        .to_dict("records")[0]
    )


def evaluate():
    config, temperature = frozen_settings()
    rows = development()
    source = cal.read(OUT / "inputs.json")
    if source != dict(
        data=HASHES,
        model=config["sha256"]["model.onnx"],
        config=cal.sha(COMPARISON_CONFIG),
        temperature=cal.sha(TEMPERATURE),
        logits=cal.sha(OUT / "logits.npy"),
    ):
        raise ValueError("Incompatible cached logits")
    logits = np.load(OUT / "logits.npy")
    if logits.shape != (len(rows), 77):
        raise ValueError("Invalid cached shape")
    labels = label_config()["id2label"]
    pred = logits.argmax(1)
    rows["prediction"] = [labels[int(i)] for i in pred]
    is_oos = rows.label.eq(-1).to_numpy()
    correct = pred == rows.label.to_numpy()
    summary = {}
    tables = {}
    for name, t in (("raw", 1.0), ("calibrated", temperature)):
        p = cal.probabilities(logits, t)
        np.testing.assert_array_equal(pred, p.argmax(1))
        msp = p.max(1)
        rows[name] = msp
        tables[name] = sweep(msp, is_oos, correct)
        fpr, tpr, _ = roc_curve(is_oos, 1 - msp)
        pd.DataFrame(dict(fpr=fpr, tpr=tpr)).to_csv(
            OUT / f"roc_{name}.csv", index=False
        )
        summary[name] = dict(
            **select(tables[name]), auroc=roc_auc_score(is_oos, 1 - msp)
        )
    threshold = summary["calibrated"]["threshold"]
    rows["accepted"] = rows.calibrated >= threshold
    rows["error"] = np.select(
        [
            is_oos & rows.accepted,
            ~is_oos & ~rows.accepted,
            ~is_oos & rows.accepted & ~correct,
        ],
        ["false_accept", "false_reject", "wrong_intent"],
        default="",
    )
    by_domain = (
        rows.loc[is_oos]
        .groupby("category")
        .agg(
            count=("accepted", "size"),
            false_accepts=("accepted", "sum"),
            false_acceptance=("accepted", "mean"),
            mean_msp=("calibrated", "mean"),
        )
    )
    by_domain["recall"] = 1 - by_domain.false_acceptance
    by_domain.to_csv(OUT / "domains.csv")
    comparison = pd.concat(tables, names=["variant", "index"]).reset_index(
        level="variant"
    )
    comparison.to_csv(OUT / "thresholds.csv", index=False)
    rows.drop(columns="text").to_csv(OUT / "decisions.csv", index=False)
    summary.update(
        temperature=temperature,
        threshold=threshold,
        inputs=source,
        policy="Accept MSP >= threshold. OOS positive. Maximize calibrated F1 with acceptance >= 0.90, then higher acceptance and lower threshold.",
    )
    (OUT / "selection.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(summary)
    print(by_domain.to_string())


def main():
    if not (OUT / "logits.npy").exists():
        score_requests()
    evaluate()

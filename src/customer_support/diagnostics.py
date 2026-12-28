"""Paired group resampling, text diagnostics and CPU measurements."""

import hashlib
import json
import platform
import re
from importlib.metadata import version
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_info, threadpool_limits

from customer_support.baseline import METRICS, evaluate, train_pipeline
from customer_support.data.baseline import folds
from customer_support.data.preparation import mask_placeholders, normalize_input
from customer_support.search import Spec, protocol


def intervals(y, predictions, groups, draws=2000):
    """Reuse the same sampled group multiplicities across models and metrics."""
    _, idx = np.unique(groups, return_inverse=True)
    count = int(idx.max() + 1)
    rng = np.random.default_rng(42)
    y = np.asarray(y)
    k = int(y.max() + 1)
    results = {name: [] for name in predictions}
    for _ in range(draws):
        w = np.bincount(rng.integers(count, size=count), minlength=count)[idx]
        actual = np.bincount(y, weights=w, minlength=k)
        for name, p in predictions.items():
            support = actual + np.bincount(p, weights=w, minlength=k)
            tp = np.bincount(y, weights=w * (p == y), minlength=k)
            results[name].append(
                [tp.sum() / w.sum(), np.mean(2 * tp / np.maximum(support, 1))]
            )
    values = {name: np.asarray(v) for name, v in results.items()}

    def bounds(ref):
        return pd.DataFrame(
            {
                name: np.percentile(v - ref, [2.5, 97.5], axis=0).T.ravel()
                for name, v in values.items()
            },
            index=["Acc low", "Acc high", "F1 low", "F1 high"],
        ).T

    return bounds(0), bounds(values["Balanced"])


def perturb(text, kind):
    if kind == "typo":
        return re.sub(
            r"\b([A-Za-z])([A-Za-z])([A-Za-z])(?=[A-Za-z])", r"\1\3\2", text, count=1
        )
    if kind == "case":
        return text.swapcase()
    if kind == "punctuation":
        return text + "?!"
    if kind == "spacing":
        return "  " + "   ".join(text.split()) + "  "
    if kind == "amount":
        numbers = re.findall(r"\d+", text)
        amounts = re.findall(r"(?:[$]\s*\d+|\d+\s+(?:pounds?|dollars?)\b)", text, re.I)
        if numbers and len(numbers) == len(amounts) and min(map(int, numbers)) >= 10:
            return re.sub(r"\d+", lambda m: str(2 * int(m[0])), text)
        return text
    if kind == "mask":
        return normalize_input(mask_placeholders(text))
    raise ValueError(kind)


def roundtrip(model, x, destination):
    joblib.dump(model, destination, compress=0)
    if hasattr(destination, "seek"):
        destination.seek(0)
    start = perf_counter()
    restored = joblib.load(destination)
    elapsed = perf_counter() - start
    np.testing.assert_array_equal(restored.predict(x), model.predict(x))
    np.testing.assert_array_equal(restored.predict_proba(x), model.predict_proba(x))
    return elapsed


SELECTED = Spec("union", 5, 1, 10.0, True)
CHANGES = ("typo", "case", "punctuation", "spacing", "amount")


def normalize_batch(texts):
    return [normalize_input(t) for t in texts]


def pipeline():
    return Pipeline(
        [
            ("normalize", FunctionTransformer(normalize_batch)),
            *SELECTED.pipeline().steps,
        ]
    )


def _fold(rows, a, b, intents):
    train, valid = rows.iloc[a], rows.iloc[b]
    model, info = train_pipeline(train, model=pipeline())
    np.testing.assert_array_equal(model.classes_, np.arange(len(intents)))
    result = valid.set_index("row_id")[["baseline", "label"]].copy()
    result["prediction"] = model.predict(valid.text)
    scores, _ = evaluate(valid.label, result.prediction, intents)
    for kind in CHANGES:
        changed = valid.model_input.map(lambda t, k=kind: perturb(t, k))
        used = changed.ne(valid.model_input)
        result[kind] = pd.array([pd.NA] * len(result), dtype="Int64")
        if used.any():
            result.loc[used.to_numpy(), kind] = model.predict(changed[used])
    return result, dict(**scores, **info)


def align(rows, parts):
    frame = pd.concat(parts, verify_integrity=True).loc[rows.row_id]
    expected = rows.set_index("row_id")[["baseline", "label"]]
    if (
        not rows.row_id.is_unique
        or not frame[expected.columns].equals(expected)
        or frame.prediction.isna().any()
        or sum(map(len, parts)) != len(rows)
    ):
        raise ValueError("Invalid out-of-fold coverage")
    return frame


def diagnostics(rows, intents, reference):
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        output = joblib.Parallel(n_jobs=2)(
            joblib.delayed(_fold)(rows, a, b, intents) for a, b in folds(rows)
        )
    parts, stats = zip(*output, strict=True)
    scores = pd.DataFrame(stats, index=[part.baseline.iloc[0] for part in parts])
    np.testing.assert_allclose(
        scores[METRICS], reference.loc[scores.index, METRICS], rtol=0, atol=1e-12
    )
    if not scores.Converged.all():
        raise ValueError("Unconverged diagnostic fit")
    return align(rows, parts), scores


def confusions(frame, intents):
    counts = confusion_matrix(frame.label, frame.prediction, labels=range(len(intents)))
    matrix = pd.DataFrame(counts, index=intents, columns=intents)
    i, j = np.nonzero(np.triu(counts + counts.T, k=1))
    pairs = pd.DataFrame(
        {
            "A": np.take(intents, i),
            "B": np.take(intents, j),
            "A to B": counts[i, j],
            "B to A": counts[j, i],
            "Total": counts[i, j] + counts[j, i],
        }
    )
    return matrix, pairs.sort_values(
        ["Total", "A", "B"], ascending=[False, True, True], ignore_index=True
    )


def robustness(frame):
    records = []
    for kind in CHANGES:
        used = frame.dropna(subset=[kind])
        old = used.prediction.eq(used.label).mean()
        new = used[kind].eq(used.label).mean()
        records.append(
            [
                kind,
                len(used),
                used.prediction.ne(used[kind]).sum(),
                old,
                new,
                100 * (old - new),
            ]
        )
    return pd.DataFrame(
        records,
        columns=[
            "Change",
            "Affected",
            "Flips",
            "Original accuracy",
            "Modified accuracy",
            "Loss (pp)",
        ],
    ).set_index("Change")


def benchmark(model, texts, warmup=50, count=500, repeats=3):
    sample = (
        np.random.default_rng(42)
        .choice(list(texts), size=count, replace=False)
        .tolist()
    )
    times = []
    with threadpool_limits(limits=1):
        for i in range(warmup):
            model.predict([sample[i % count]])
        for _ in range(repeats):
            for text in sample:
                start = perf_counter()
                model.predict([text])
                times.append(1000 * (perf_counter() - start))
        pools = {p["prefix"]: p["num_threads"] for p in threadpool_info()}
    return {
        "warmup": warmup,
        "count": count,
        "repeats": repeats,
        "threads": pools,
        **{f"P{q} ms": float(np.percentile(times, q)) for q in (50, 95, 99)},
    }


def export(rows, mapping, folder):
    with threadpool_limits(limits=1):
        model, info = train_pipeline(rows, model=pipeline())
        np.testing.assert_array_equal(
            model.classes_, np.arange(len(mapping["id_to_intent"]))
        )
        if not info["Converged"]:
            raise ValueError("Final fit did not converge")
        path = folder / "model.joblib"
        load = roundtrip(model, rows.text, path)
        restored = joblib.load(path)
        timing = benchmark(restored, rows.text)
    config = {name: vec.get_params() for name, vec in model["tfidf"].transformer_list}
    for params in config.values():
        params["dtype"] = str(params["dtype"])
    config["classifier"] = model["classifier"].get_params()
    report = {
        **info,
        "features": int(model["classifier"].coef_.shape[1]),
        "bytes": path.stat().st_size,
        "load ms": 1000 * load,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "cpu": platform.processor(),
        "timing": timing,
    }
    metadata = dict(
        report=report,
        configuration=config,
        mapping=mapping,
        protocol=protocol(rows, mapping),
        joblib=version("joblib"),
        normalization="NFC and whitespace collapse",
    )
    (folder / "model.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return report

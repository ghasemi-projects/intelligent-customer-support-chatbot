"""Frozen-fold TF-IDF comparison with resumable, per-fold measurements."""

import hashlib
import json
import platform
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed, parallel_config
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from customer_support.baseline import METRICS, build_pipeline, evaluate, train_pipeline
from customer_support.data.baseline import MODEL_SHA256, folds, validate_labels
from customer_support.data.splitting import FOLDS

C_VALUES = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)


@dataclass(frozen=True)
class Spec:
    family: str = "word"
    order: int = 2
    min_df: int = 2
    C: float = 1.0
    balanced: bool = True

    def pipeline(self):
        model = build_pipeline("balanced" if self.balanced else None)
        model.set_params(classifier__alpha=1 / self.C)
        word = model["tfidf"].set_params(
            ngram_range=(1, self.order if self.family == "word" else 2),
            min_df=self.min_df,
        )
        if self.family != "word":
            char = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, self.order),
                min_df=self.min_df,
                sublinear_tf=True,
            )
            model.set_params(
                tfidf=char
                if self.family == "char"
                else FeatureUnion([("word", word), ("char", char)])
            )
        return model


REFERENCE = Spec(min_df=1)
FAMILIES = {"word": (1, 2, 3), "char": (5, 6), "union": (5, 6)}


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def protocol(rows, mapping):
    validate_labels(rows, mapping)
    fields = ["row_id", "group", "baseline", "model_input", "label"]
    data = rows[fields].to_csv(index=False, lineterminator="\n").encode()
    return dict(
        dataset=MODEL_SHA256,
        inputs=hashlib.sha256(data).hexdigest(),
        labels=digest(mapping),
        folds=list(FOLDS),
        metrics=METRICS,
        versions=[
            platform.python_version(),
            sklearn.__version__,
            np.__version__,
            pd.__version__,
            scipy.__version__,
        ],
        code=[
            hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in (
                Path(__file__),
                Path(__file__).with_name("baseline.py"),
                Path(__file__).parent / "data/baseline.py",
            )
        ],
    )


def identity(context, spec, fold):
    return {"protocol": context, "spec": asdict(spec), "fold": fold}


def read_cache(folder, key):
    path = folder / (digest(key) + ".json")
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        checksum = record.pop("checksum")
        if record["key"] == key and checksum == digest(record):
            return record["result"]
    except (ValueError, TypeError, KeyError, AttributeError):
        pass
    return None


def write_cache(folder, key, result):
    record = dict(key=key, result=result)
    record["checksum"] = digest(record)
    path = folder / (digest(key) + ".json")
    temp = path.with_suffix(f".{uuid4().hex}.tmp")
    temp.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def fit_fold(rows, train_ix, valid_ix, intents, spec, key, folder):
    train, valid = rows.iloc[train_ix], rows.iloc[valid_ix]
    model, info = train_pipeline(train, model=spec.pipeline())
    pred = model.predict(valid.model_input)
    scores, _ = evaluate(valid.label, pred, intents)
    result = {**scores, **info, "Features": int(model["classifier"].n_features_in_)}
    write_cache(folder, key, result)
    return result


def measure(rows, mapping, specs, folder, context, splits, jobs=2):
    if jobs not in (1, 2):
        raise ValueError("Use one or two workers")
    folder.mkdir(parents=True, exist_ok=True)
    intents = [mapping["id_to_intent"][str(i)] for i in range(77)]
    tasks = []
    for spec in specs:
        for fold, (a, b) in zip(FOLDS, splits, strict=True):
            key = identity(context, spec, fold)
            if read_cache(folder, key) is None:
                tasks.append(delayed(fit_fold)(rows, a, b, intents, spec, key, folder))
    if tasks:
        with parallel_config(backend="loky", inner_max_num_threads=1):
            Parallel(n_jobs=jobs, batch_size=1, pre_dispatch=jobs)(tasks)
    return {
        s: pd.DataFrame(
            [read_cache(folder, identity(context, s, k)) for k in FOLDS], index=FOLDS
        )
        for s in specs
    }


def stage_a():
    return [
        Spec(family, order, 3)
        for family, orders in FAMILIES.items()
        for order in orders
    ]


def ranking(item):
    spec, frame = item
    return (
        not frame.Converged.all(),
        -frame["Macro F1"].mean(),
        frame["Macro F1"].std(ddof=1),
        frame.Features.mean(),
        digest(asdict(spec)),
    )


def stage_b(results):
    winners = []
    for spec, _ in sorted(results.items(), key=ranking):
        if spec.family not in {s.family for s in winners}:
            winners.append(spec)
        if len(winners) == 2:
            break
    return [replace(s, C=c) for s in winners for c in C_VALUES]


def stage_c(results, paths):
    chosen = []
    for family in dict.fromkeys(s.family for s in paths):
        s = min(
            (s for s in paths if s.family == family),
            key=lambda x: ranking((x, results[x])),
        )
        chosen.extend(
            [replace(s, min_df=1), replace(s, min_df=2), replace(s, balanced=False)]
        )
    return chosen


def search(rows, mapping, folder, jobs=2):
    context = protocol(rows, mapping)
    splits = folds(rows)
    results, stages = {}, {}

    def run(stage, specs):
        new = [s for s in dict.fromkeys(specs) if s not in results]
        stages.update(dict.fromkeys(new, stage))
        results.update(measure(rows, mapping, new, folder, context, splits, jobs))

    run("A", stage_a())
    paths = stage_b(results)
    run("B", paths)
    run("C", stage_c(results, paths))
    run("Reference", [REFERENCE, replace(REFERENCE, balanced=False)])
    return results, stages, paths

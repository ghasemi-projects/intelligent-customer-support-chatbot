"""CPU baselines and fixed-label evaluation."""

import warnings
from time import perf_counter

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

from customer_support.data.baseline import folds, validate_labels
from customer_support.data.splitting import FOLDS

METRICS = ["Accuracy", "Macro precision", "Macro recall", "Macro F1", "Weighted F1"]


def build_pipeline(class_weight=None):
    """Keep contractions intact, including straight and curly apostrophes."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=r"(?u)\b\w+(?:['\u2019]\w+)*\b",
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                    stop_words=None,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    alpha=1.0,  # 1 / C in scikit-learn 1.10
                    l1_ratio=0.0,
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=42,
                    class_weight=class_weight,
                ),
            ),
        ]
    )


def train_pipeline(train, class_weight=None, *, model=None):
    if model is None:
        model = build_pipeline(class_weight)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        start = perf_counter()
        model.fit(train.model_input, train.label)
        seconds = perf_counter() - start
    return model, {
        "Fit seconds": seconds,
        "Iterations": int(model["classifier"].n_iter_.max()),
        "Converged": not any(
            issubclass(w.category, ConvergenceWarning) for w in caught
        ),
        "Warnings": " | ".join(str(w.message) for w in caught) or "None",
    }


def evaluate(y_true, y_pred, intents):
    labels = list(range(len(intents)))
    if not (set(y_true) | set(y_pred)).issubset(labels):
        raise ValueError("Unknown class ID")
    p, r, f, n = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    detail = pd.DataFrame(
        {"Precision": p, "Recall": r, "F1": f, "Support": n}, index=intents
    )
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro precision": p.mean(),
        "Macro recall": r.mean(),
        "Macro F1": f.mean(),
        "Weighted F1": f @ n / n.sum(),
    }, detail


def cross_validate(rows, mapping):
    """Fit fresh pipelines and retain only scores and source-indexed predictions."""
    validate_labels(rows, mapping)
    intents = [mapping["id_to_intent"][str(i)] for i in range(77)]
    if not rows.row_id.is_unique:
        raise ValueError("Duplicate source ID")
    predictions = rows.set_index("row_id")[["baseline", "label"]].copy()
    results = []
    for fold, (a, b) in zip(FOLDS, folds(rows), strict=True):
        train, valid = rows.iloc[a], rows.iloc[b]
        for name, weight in [("Unweighted", None), ("Balanced", "balanced")]:
            model, info = train_pipeline(train, weight)
            pred = model.predict(valid.model_input)
            scores, _ = evaluate(valid.label, pred, intents)
            predictions.loc[valid.row_id, name] = pred
            results.append({"Fold": fold, "Model": name, **scores, **info})
            del model
    if predictions.isna().any().any():
        raise ValueError("Missing out-of-fold predictions")
    return pd.DataFrame(results), predictions.astype(
        {"Unweighted": int, "Balanced": int}
    )

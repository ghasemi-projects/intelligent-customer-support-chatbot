"""Score the frozen classifiers once on the complete official BANKING77 test set."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from customer_support import optimization as opt
from customer_support.baseline import evaluate
from customer_support.data.preparation import normalize_input

ROOT = opt.ft.PROJECT_ROOT
OUT = ROOT / "artifacts/final_evaluation"
BASE = ROOT / "artifacts/baseline"
TEST = "1f40f777c33f0edfa6c530ff84fe2878db6490838c12d22d036f626948905341"
LR = "b69f915ad74f8d8758a90fe0985d7592c6c32ec983483808d4421d9458b12a51"


def verified_inputs():
    source = opt.read(ROOT / "configs/datasets.json")["banking77"]
    config = opt.read(ROOT / "configs/distilbert_deployment.json")
    folder = ROOT / config["tokenizer_path"]
    manifest = opt.SOURCE / "fingerprints.json"
    baseline = opt.read(BASE / "model.json")
    labels = json.loads(json.dumps(opt.ft.label_config()))
    path = ROOT / "data/processed/banking77/test.parquet"
    if not (
        opt.sha(path) == TEST == source["sha256"]["test.parquet"]
        and opt.sha(BASE / "model.joblib") == LR == baseline["report"]["sha256"]
        and opt.sha(manifest) == opt.MANIFEST
        and all(opt.sha(opt.SOURCE / f) == h for f, h in opt.read(manifest).items())
        and opt.sha(ROOT / "configs/distilbert_deployment.json")
        == "137b46c21508b2b670fc6cfa2b25b39021c2675a753260e24eee5273f66f3ac0"
        and all(opt.sha(folder / f) == h for f, h in config["sha256"].items())
        and baseline["mapping"]["id_to_intent"] == labels["id2label"]
        and opt.read(folder / "labels.json")
        == labels
        == opt.read(opt.SOURCE / "labels.json")
        and all(
            opt.sha(opt.SOURCE / "best" / f) == config["sha256"][f]
            for f in (
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "vocab.txt",
            )
        )
    ):
        raise ValueError("Frozen inputs or label mapping mismatch")
    rows = pd.read_parquet(path)
    if (
        len(rows) != 3080
        or rows.isna().any().any()
        or rows.label.value_counts().to_dict() != dict.fromkeys(range(77), 40)
    ):
        raise ValueError("Official test structure mismatch")
    print("Verified 3080 records, 77 labels and all packages")
    return rows, source["labels"], folder


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    rows, intents, folder = verified_inputs()
    OUT.mkdir(exist_ok=True)
    predictions = pd.DataFrame(
        {"row_id": np.arange(len(rows)), "label": rows.label.to_numpy()}
    )
    tokenizer = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, use_fast=True
    )
    metrics = {}
    for name in ("TFIDF", "FP32", "INT8"):
        file = OUT / f"{name}_logits.npy"
        digest = file.with_suffix(".sha256")
        if file.exists():
            if opt.sha(file) != digest.read_text():
                raise ValueError("Invalid cached logits")
            scores = np.load(file)
        else:
            if name == "TFIDF":
                model = joblib.load(BASE / "model.joblib")
                np.testing.assert_array_equal(model.classes_, np.arange(77))
                scores = model.decision_function(rows.text.map(normalize_input))
            else:
                model = (
                    opt.load_model()
                    if name == "FP32"
                    else opt.session(folder / "model.onnx")
                )
                scores = np.vstack(
                    [
                        opt.forward(model, opt.encode(tokenizer, [text]))
                        for text in rows.text
                    ]
                )
            if scores.shape != (3080, 77) or not np.isfinite(scores).all():
                raise ValueError("Invalid class scores")
            with file.open("xb") as stream:
                np.save(stream, scores)
            digest.write_text(opt.sha(file))
        pred = scores.argmax(axis=1)
        predictions[name] = pred
        metrics[name], detail = evaluate(rows.label, pred, intents)
        detail.to_csv(OUT / f"{name}_intents.csv")
        matrix = confusion_matrix(rows.label, pred, labels=range(77))
        pd.DataFrame(matrix, index=intents, columns=intents).to_csv(
            OUT / f"{name}_confusion.csv"
        )
        print(name, metrics[name], flush=True)
    predictions.to_parquet(OUT / "predictions.parquet", index=False)
    opt.write(OUT / "metrics.json", metrics)
    print("Agreement", predictions.FP32.eq(predictions.INT8).sum())


DEPLOYED = OUT / "roberta_int8"


def deployment_inputs():
    from customer_support import calibration as cal
    from customer_support import routing
    from customer_support.data.export import OOS_SHA, oos_digest

    bank, labels, _ = verified_inputs()
    cfg, fit, gate = routing.settings()
    folder = cal.DATA.parent
    meta = opt.read(folder / "metadata.json")
    oos = meta["oos"]
    manifest = opt.read(ROOT / "configs/oos_selection.json")
    for package, files in [
        (folder, meta["sha256"]),
        (folder, oos["sha256"]),
        (routing.adv.OUT, gate["verification_sha256"]),
    ]:
        opt.check_package(package, files)
    report = opt.read(cal.OUTPUT / "temperature.json")
    if not (
        opt.sha(cal.CONFIG.with_name("oos_deployment.json"))
        == "03fdc07e15a7928c6309b4569b9080c7b3acc01343ac2508c98bfe6425539354"
        and meta["assignment_sha256"] == cal.FROZEN
        and meta["sha256"]["transformer_train.parquet"] == gate["index"]["data"]
        and meta["sha256"]["calibration.parquet"] == fit["calibration_data_sha256"]
        and report["temperature"] == fit["temperature"]
        and report["deployment"] == cfg
        and opt.sha(cal.OUTPUT / "temperature.json") == fit["fit_sha256"]
        and opt.sha(cal.OUTPUT / "logits.npy") == fit["logits_sha256"]
        and oos["sha256"]["oos_evaluation.parquet"]
        == "08497aae1170a20dcb4b20d5bbc35534a058c473fec3684e84401dfcad17157f"
        and manifest["selection_sha256"] == oos["selection_sha256"] == OOS_SHA
    ):
        raise ValueError("Unexpected deployment or dataset provenance")
    other = pd.read_parquet(folder / "oos_evaluation.parquet")
    if not (
        len(other) == 212
        and other.source_id.is_unique
        and other.review_group.is_unique
        and other.split.eq("validation").all()
        and other.revision.eq(manifest["revision"]).all()
        and oos_digest(other) == OOS_SHA["evaluation"]
        and other.category.value_counts().to_dict() == oos["categories"]["evaluation"]
        and all(
            sorted(other.loc[other.category.eq(k), "source_id"]) == sorted(ids)
            for k, ids in manifest["source_ids"]["validation"].items()
        )
    ):
        raise ValueError("OOS membership mismatch")
    old = pd.read_parquet(OUT / "predictions.parquet")
    np.testing.assert_array_equal(old.row_id, np.arange(len(bank)))
    np.testing.assert_array_equal(old.label, bank.label)
    for name in ("TFIDF", "FP32", "INT8"):
        file = OUT / f"{name}_logits.npy"
        if opt.sha(file) != file.with_suffix(".sha256").read_text():
            raise ValueError("Historical score mismatch")
        np.testing.assert_array_equal(old[name], np.load(file).argmax(1))
    router = routing.Router()
    print(
        "Deployment, calibration, frozen partitions and comparison scores verified",
        flush=True,
    )
    return bank, other, labels, old, router


def score_pipeline(bank, other, router, dest=DEPLOYED):
    texts = bank.text.tolist() + other.text.tolist()
    results = []
    scores = []
    for i, text in enumerate(texts, 1):
        route, x = router.route_with_logits(text)
        results.append(route)
        scores.append(x[0])
        if i % 500 == 0:
            print("Scored", i, flush=True)
    frame = pd.DataFrame(results)
    frame["source_id"] = pd.concat(
        [bank.get("source_id", pd.Series(np.arange(len(bank)))), other.source_id],
        ignore_index=True,
    )
    frame["category"] = ["bank"] * len(bank) + other.category.tolist()
    frame["label"] = np.r_[bank.label, np.full(len(other), -1)]
    frame.to_parquet(dest / "routes.parquet", index=False)
    np.save(dest / "logits.npy", np.vstack(scores))
    opt.write(
        dest / "scores.json",
        {f: opt.sha(dest / f) for f in ("logits.npy", "routes.parquet")},
    )
    print("Saved", len(frame), "batch-one scores", flush=True)


def report_pipeline(bank, other, labels, old, router, dest=DEPLOYED):
    from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

    from customer_support import calibration as cal

    opt.check_package(dest, opt.read(dest / "scores.json"))
    routes = pd.read_parquet(dest / "routes.parquet")
    logits = np.load(dest / "logits.npy")
    n = len(bank)
    y = bank.label.to_numpy()
    np.testing.assert_array_equal(
        routes.source_id,
        pd.concat(
            [bank.get("source_id", pd.Series(np.arange(n))), other.source_id],
            ignore_index=True,
        ),
    )
    np.testing.assert_array_equal(routes.label, np.r_[y, np.full(len(other), -1)])
    np.testing.assert_array_equal(
        routes.category, ["bank"] * n + other.category.tolist()
    )
    np.testing.assert_array_equal(routes.prediction, logits.argmax(1))
    np.testing.assert_allclose(
        routes.confidence,
        cal.probabilities(logits, router.temperature).max(1),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        routes.accepted, routes.similarity >= router.gate["accept_if_similarity_gte"]
    )
    pred = routes.prediction.to_numpy()[:n]
    metrics, detail = evaluate(y, pred, labels)
    detail.to_csv(dest / "per_intent.csv")
    matrix = confusion_matrix(y, pred, labels=range(77))
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(dest / "confusion.csv")
    compare = {}
    for name in ("TFIDF", "FP32", "INT8"):
        ref = old[name].to_numpy()
        compare[name] = dict(
            corrected=int(((ref != y) & (pred == y)).sum()),
            lost=int(((ref == y) & (pred != y)).sum()),
            agreement=int((ref == pred).sum()),
        )
    calibration = {}
    bins = {}
    for key, temp in [("raw", 1.0), ("calibrated", router.temperature)]:
        calibration[key], bins[key], guess, _ = cal.diagnostics(logits[:n], y, temp)
        np.testing.assert_array_equal(pred, guess)
    pd.concat(bins, names=["stage", "bin"]).to_csv(dest / "bins.csv")
    positive = routes.label.lt(0)
    rejected = ~routes.accepted
    p, r, f, _ = precision_recall_fscore_support(
        positive, rejected, average="binary", zero_division=0
    )
    accepted = routes.accepted.to_numpy()[:n]
    routing = dict(
        precision=p,
        recall=r,
        f1=f,
        auroc=roc_auc_score(positive, 1 - routes.similarity),
        false_acceptance=float(routes.accepted[positive].mean()),
        accepted_oos=int(routes.accepted[positive].sum()),
        accepted_bank=int(accepted.sum()),
        acceptance=accepted.mean(),
        accepted_correct=int((pred[accepted] == y[accepted]).sum()),
        accepted_accuracy=(pred[accepted] == y[accepted]).mean(),
    )
    groups = {}
    for group, df in routes[positive].groupby("category"):
        use = ~positive | routes.category.eq(group)
        groups[group] = dict(
            count=len(df),
            accepted=int(df.accepted.sum()),
            recall=float((~df.accepted).mean()),
            false_acceptance=float(df.accepted.mean()),
            auroc=roc_auc_score(positive[use], 1 - routes.similarity[use]),
        )
    report = dict(
        metrics=metrics,
        paired=compare,
        calibration=calibration,
        routing=routing,
        categories=groups,
    )
    opt.write(dest / "results.json", report)
    print(report, flush=True)
    return routes


def benchmark_pipeline(bank, other, router, routes):
    import time

    from threadpoolctl import threadpool_info

    from customer_support import routing

    cfg, _, gate = routing.settings()
    configs = [
        routing.cal.CONFIG.with_name(f"{s}.json")
        for s in ("model_deployment", "model_calibration", "oos_deployment")
    ]
    sizes = dict(
        classifier=sum(
            (ROOT / cfg["tokenizer_path"] / k).stat().st_size for k in cfg["sha256"]
        ),
        encoder=sum(
            (routing.adv.BGE / k).stat().st_size for k in gate["index"]["files"]
        ),
        index=(routing.adv.OUT / "index.npy").stat().st_size,
        configs=sum(
            p.stat().st_size for p in configs + [ROOT / "configs/datasets.json"]
        ),
    )
    sample = np.random.default_rng(42).permutation(len(routes))[:550]
    requests = bank.text.tolist() + other.text.tolist()
    times = []
    for rep in range(3):
        for i in sample[:50]:
            router.route(requests[i])
        elapsed = []
        for i in sample[50:]:
            text = requests[i]
            start = time.perf_counter_ns()
            result = router.route(text)
            elapsed.append((time.perf_counter_ns() - start) / 1e6)
            reference = routes.iloc[i]
            if any(
                result[k] != reference[k]
                for k in ("prediction", "confidence", "similarity", "accepted")
            ):
                raise ValueError("Non-deterministic routing")
        times.append(elapsed)
        print(rep + 1, np.percentile(elapsed, [50, 95, 99]), flush=True)
    threads = [(p["prefix"], p["num_threads"]) for p in threadpool_info()]
    if any(n != 1 for _, n in threads):
        raise ValueError("Unexpected thread count")
    result = dict(
        package_bytes=sizes,
        total_bytes=sum(sizes.values()),
        p_ms=np.percentile(times, [50, 95, 99]).tolist(),
        warmup=50,
        timed=500,
        repetitions=3,
        threads=threads,
        batch=1,
        request_order=sample.tolist(),
        config_sha256={p.name: opt.sha(p) for p in configs},
    )
    np.save(DEPLOYED / "latency_ms.npy", times)
    opt.write(DEPLOYED / "benchmark.json", result)
    print(sizes, result["total_bytes"] / 2**20, result["p_ms"])


def deployment():
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        bank, other, labels, old, router = deployment_inputs()
        DEPLOYED.mkdir(exist_ok=True)
        if not (DEPLOYED / "scores.json").exists():
            score_pipeline(bank, other, router)
        routes = report_pipeline(bank, other, labels, old, router)
        if not (DEPLOYED / "benchmark.json").exists():
            benchmark_pipeline(bank, other, router, routes)


def sensitivity():
    from threadpoolctl import threadpool_limits

    from customer_support import routing
    from customer_support.diagnostics import perturb

    data = ROOT / "data/processed/banking77"
    meta = opt.read(data / "metadata.json")
    opt.check_package(data, meta["sha256"])
    opt.check_package(
        ROOT / "configs",
        {
            "model_deployment.json": "1fb124b8dccab44abc9992c5945045b2fe1945c207952467895b02e072691bb9",
            "model_calibration.json": "403a6f1edbfb5644d854abddbce370a13f441a8bcf38b4148e142632786e6946",
            "oos_deployment.json": "03fdc07e15a7928c6309b4569b9080c7b3acc01343ac2508c98bfe6425539354",
        },
    )
    if opt.sha(data / "test.parquet") != TEST:
        raise ValueError("Frozen test data changed")
    opt.check_package(DEPLOYED, opt.read(DEPLOYED / "scores.json"))
    test = pd.read_parquet(data / "test.parquet")
    saved = pd.read_parquet(DEPLOYED / "routes.parquet").query("category == 'bank'")
    np.testing.assert_array_equal(saved.source_id, np.arange(len(test)))
    np.testing.assert_array_equal(saved.label, test.label)
    dest = OUT / "sensitivity"
    dest.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        router = routing.Router()
        cache = {
            normalize_input(t): (int(p), bool(a))
            for t, p, a in zip(test.text, saved.prediction, saved.accepted, strict=True)
        }
        for kind in ("typo", "case", "punctuation", "spacing"):
            path = dest / f"{kind}.parquet"
            if path.exists():
                if opt.sha(path) != path.with_suffix(".sha256").read_text():
                    raise ValueError("Invalid perturbation cache")
                continue
            rows = []
            for i, t in enumerate(test.text):
                variant = t.lower() if kind == "case" else perturb(t, kind)
                key = normalize_input(variant)
                if key not in cache:
                    result = router.route(key)
                    cache[key] = result["prediction"], result["accepted"]
                rows.append((i, variant != t, key != normalize_input(t), *cache[key]))
            pd.DataFrame(
                rows,
                columns=["source_id", "edited", "changed", "prediction", "accepted"],
            ).to_parquet(path, index=False)
            path.with_suffix(".sha256").write_text(opt.sha(path))
            print(kind, len(cache), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--deployment",
        action="store_true",
        help="Evaluate frozen RoBERTa and BGE routing",
    )
    mode.add_argument("--sensitivity", action="store_true")
    args = parser.parse_args()
    if args.sensitivity:
        sensitivity()
    elif args.deployment:
        deployment()
    else:
        main()

"""Bounded BANKING77 DistilBERT search. One fresh process per candidate."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import torch
from torch.nn.functional import cross_entropy

from customer_support import finetune as run
from customer_support import transformer as ft

INITIAL = "distilbert-ec13c3049f4d6fdb"
ARCHIVE = "982f28a6c671b29c860b280ef3d661b1eb866d83075b2a7940814f20c60d8b09"
GRID = ((3, False), (2, False), (5, False), (2, True), (3, True), (5, True))
SCORES = (
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "loss",
)


def name(index):
    lr, balanced = GRID[index]
    return f"{lr}e-5-{'balanced' if balanced else 'none'}"


def search_root(base):
    if run.run_dir(base).name != INITIAL:
        raise ValueError(
            "Restore the approved Part 2 archive before applying this update"
        )
    return base / ("search-" + run.sha(Path(__file__))[:16])


def weights(train):
    if len(train) != 7999 or not train.transformer.eq("train").all():
        raise ValueError("Class weights require the frozen training split")
    counts = torch.bincount(torch.tensor(train.label.tolist()), minlength=77)
    if len(counts) != 77 or not counts.all():
        raise ValueError("Missing or invalid label")
    return len(train) / (77 * counts.float())


def loss_function(model, weight):
    def compute(outputs, labels, num_items_in_batch=None):
        # One physical batch per update. Keep evaluation identical across runs.
        return cross_entropy(
            outputs.logits.float(), labels, weight=weight if model.training else None
        )

    return compute


def reference(base):
    archive = base / INITIAL / "results.zip"
    if run.sha(archive) != ARCHIVE:
        raise ValueError("Initial results archive mismatch")
    with ZipFile(archive) as z:
        with z.open("history.csv") as data:
            frame = pd.read_csv(data)
        summary = json.loads(z.read("validation.json"))
    if (
        len(frame) != 10
        or summary["best"]["epoch"] != 7
        or summary["stop"] != "early stopping"
        or abs(summary["best"]["eval_macro_f1"] - 0.9237068314077578) > 1e-12
    ):
        raise ValueError("Unexpected initial metrics")
    return frame, summary


class Budget(run.EpochGuard):
    def __init__(self, deadline, session):
        super().__init__(deadline)
        self.session = session

    def on_save(self, args, state, control, **kwargs):
        super().on_save(args, state, control, **kwargs)
        run.write(
            self.session,
            dict(
                seconds=time.monotonic() - self.begin,
                complete=False,
                step=state.global_step,
            ),
        )
        if shutil.disk_usage(args.output_dir).free < 1.5 * 2**30:
            control.should_training_stop = True
            print("Low Drive storage. Pausing at checkpoint.")


def duration(directory):
    segments = [run.read(p) for p in directory.glob("session-*.json")]
    seconds = sum(s["seconds"] for s in segments)
    exact = bool(segments) and all(s["complete"] for s in segments)
    return seconds, exact


def record(directory, state):
    frame = run.history(state)
    row = frame.loc[frame.step.eq(state["best_global_step"])].iloc[0]
    if row.eval_macro_f1 != frame.eval_macro_f1.max():
        raise ValueError("Best checkpoint mismatch")
    frame.to_csv(directory / "history.csv", index=False)
    run.plot(frame, directory / "curves.png")
    seconds, exact = duration(directory)
    run.write(
        directory / "result.json",
        dict(
            best=row.to_dict(),
            best_checkpoint=Path(state["best_model_checkpoint"]).name,
            stop="epoch limit"
            if state["global_step"] == state["max_steps"]
            else "early stopping",
            seconds=seconds,
            exact=exact,
            epochs=len(frame),
        ),
    )


def candidate(directory, index, deadline):
    if index not in range(1, len(GRID)) or directory.name != name(index):
        raise ValueError("Only the five pending configurations can train")
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "result.json").exists():
        return
    path, state = run.latest(directory)
    if state and run.finished(state):
        record(directory, state)
        return
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability()[0] < 7:
        raise RuntimeError("One FP16 GPU required")
    free = shutil.disk_usage(directory).free / 2**30
    print(name(index), "Drive free GiB", round(free, 2), "resume", path, flush=True)
    if free < (3 if path is None else 1.5):
        raise RuntimeError("Insufficient Drive space for the next checkpoint rotation")
    train, valid = ft.load_splits()
    lr, balanced = GRID[index]
    args = ft.training_args(directory, fp16=True)
    args.learning_rate = float(f"{lr}e-5")
    args.save_total_limit = 2
    tokenizer = ft.tokenizer_for_revision()
    trainer = ft.build_trainer(
        args,
        tokenizer,
        ft.encode(train, tokenizer, 128),
        ft.encode(valid, tokenizer, 128),
        metrics=run.metrics,
    )
    assert trainer.accelerator.scaler is not None
    assert trainer.model.config.id2label == ft.label_config()["id2label"]
    assert (
        args.gradient_accumulation_steps == 1 and args.per_device_train_batch_size == 32
    )
    weight = weights(train) if balanced else None
    if balanced:
        trainer.compute_loss_func = loss_function(trainer.model, weight.to(args.device))
    config = run.configuration()
    config.update(
        loss="balanced cross entropy" if balanced else config["loss"],
        validation_loss="unweighted cross entropy",
        class_weights=weight.tolist() if balanced else None,
        arguments=args.to_dict(),
        gpu=torch.cuda.get_device_name(),
        versions={p: version(p) for p in ("torch", "transformers", "accelerate")},
    )
    run.write(directory / "training.json", config)
    if time.time() + 300 >= deadline:
        return
    session = directory / f"session-{time.time_ns()}.json"
    guard = Budget(deadline, session)
    trainer.add_callback(guard)
    run.write(session, dict(seconds=0, complete=False))
    guard.begin = time.monotonic()
    trainer.train(resume_from_checkpoint=str(path) if path else None)
    run.write(
        session,
        dict(
            seconds=time.monotonic() - guard.begin,
            complete=True,
            step=trainer.state.global_step,
        ),
    )
    _, state = run.latest(directory)
    if run.finished(state):
        record(directory, state)


def compare(root, initial):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    rows = []
    for i, (lr, balanced) in enumerate(GRID):
        directory = root / name(i)
        row = dict(
            configuration=name(i),
            learning_rate=float(f"{lr}e-5"),
            weight="balanced" if balanced else "none",
        )
        rows.append(row)
        if i == 0:
            frame, result = initial
        elif (directory / "result.json").exists():
            frame = pd.read_csv(directory / "history.csv")
            result = run.read(directory / "result.json")
        elif (directory / "history.csv").exists():
            frame = pd.read_csv(directory / "history.csv")
            result = None
        else:
            row["status"] = "pending"
            continue
        row.update(
            epochs=len(frame), train_seconds=frame.train_seconds.sum(), status="paused"
        )
        if result:
            best = result["best"]
            row.update({s: best["eval_" + s] for s in SCORES})
            row.update(
                best_epoch=int(best["epoch"]),
                status=result["stop"],
                convergence="plateau (patience 3)"
                if result["stop"] == "early stopping"
                else "epoch limit, uncertain",
                elapsed_seconds=result.get("seconds") if result.get("exact") else None,
                timing="unavailable"
                if not i
                else "measured"
                if result["exact"]
                else "partial",
                partial_seconds=result.get("seconds")
                if not result.get("exact")
                else None,
            )
        for ax, field, title in zip(
            axes,
            ("loss", "eval_loss", "eval_macro_f1"),
            (
                "Training loss (objectives differ)",
                "Validation cross-entropy",
                "Validation macro F1",
            ),
            strict=True,
        ):
            ax.plot(frame.epoch, frame[field], marker=".", label=name(i))
            ax.set(xlabel="Epoch", title=title)
    axes[-1].legend(fontsize=8)
    fig.savefig(root / "comparison.png", dpi=150)
    plt.close(fig)
    table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False, kind="stable")
    table.insert(
        0, "rank", table.macro_f1.rank(ascending=False, method="first").astype("Int64")
    )
    table.to_csv(root / "comparison.csv", index=False)
    print(
        table[["configuration", "macro_f1", "status"]].to_string(index=False),
        flush=True,
    )


def schedule(base, deadline, report=False):
    root = search_root(base)
    initial = reference(base)
    root.mkdir(exist_ok=True)
    print(root, flush=True)
    compare(root, initial)
    if report:
        return
    for i in range(1, len(GRID)):
        directory = root / name(i)
        if (directory / "result.json").exists():
            continue
        if time.time() + 300 >= deadline:
            print("Shared session budget reached")
            break
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "customer_support.distilbert_search",
                str(base),
                str(deadline),
                "--candidate",
                str(i),
            ],
            check=True,
        )
        compare(root, initial)
        if not (directory / "result.json").exists():
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("deadline", type=float)
    parser.add_argument("--candidate", type=int, choices=range(1, len(GRID)))
    parser.add_argument("--report", action="store_true")
    options = parser.parse_args()
    if options.candidate:
        candidate(
            search_root(options.base) / name(options.candidate),
            options.candidate,
            options.deadline,
        )
    else:
        schedule(options.base, options.deadline, options.report)

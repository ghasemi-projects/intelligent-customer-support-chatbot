"""One-GPU BANKING77 training with epoch-level Drive recovery."""

import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
from importlib.metadata import version
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import TrainerCallback

from customer_support import transformer as ft

FILES = (
    "model.safetensors",
    "config.json",
    "optimizer.pt",
    "scheduler.pt",
    "scaler.pt",
    "rng_state.pth",
    "trainer_state.json",
    "training_args.bin",
    "tokenizer.json",
)
STEPS = 250
LIMIT = 128


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(pred):
    y = pred.label_ids
    guess = pred.predictions.argmax(axis=-1)
    p, r, f, _ = precision_recall_fscore_support(
        y, guess, labels=range(77), average="macro", zero_division=0
    )
    return dict(
        accuracy=float(accuracy_score(y, guess)),
        macro_precision=float(p),
        macro_recall=float(r),
        macro_f1=float(f),
        weighted_f1=float(f1_score(y, guess, average="weighted", zero_division=0)),
    )


def history(state):
    rows = {}
    for entry in state["log_history"]:
        if "loss" in entry or "eval_loss" in entry:
            rows.setdefault(entry["step"], {}).update(entry)
    result = pd.DataFrame(rows.values()).sort_values("epoch")
    keys = [
        "epoch",
        "step",
        "loss",
        "eval_loss",
        "eval_accuracy",
        "eval_macro_precision",
        "eval_macro_recall",
        "eval_macro_f1",
        "eval_weighted_f1",
        "learning_rate",
        "train_seconds",
        "micro_batch",
    ]
    result = result[keys]
    if result.isna().any().any() or result.step.tolist() != list(
        range(STEPS, state["global_step"] + 1, STEPS)
    ):
        raise ValueError("Incomplete epoch history")
    return result


def finished(state):
    counter = state["stateful_callbacks"]["EarlyStoppingCallback"]["attributes"][
        "early_stopping_patience_counter"
    ]
    return state["global_step"] >= state["max_steps"] or counter >= 3


def validate_checkpoint(path):
    state = read(path / "trainer_state.json")
    if (
        state["max_steps"] != 15 * STEPS
        or state["epoch"] * STEPS != state["global_step"]
        or path.name != f"checkpoint-{state['global_step']}"
        or not state["best_model_checkpoint"]
    ):
        raise ValueError("Unexpected checkpoint schedule")
    finished(state)
    history(state)
    return state


def hashes(path):
    if any(not (path / name).stat().st_size for name in FILES):
        raise ValueError("Empty checkpoint file")
    return {name: sha(path / name) for name in FILES}


def latest(directory):
    paths = sorted(
        directory.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]),
        reverse=True,
    )
    for path in paths:
        try:
            expected = read(path / "complete.json")
            if expected != hashes(path):
                raise ValueError("Checksum mismatch")
            state = validate_checkpoint(path)
            best = Path(state["best_model_checkpoint"])
            if best.parent != directory or (
                best != path
                and sha(best / "model.safetensors")
                != read(best / "complete.json")["model.safetensors"]
            ):
                raise ValueError("Missing or damaged best checkpoint")
            return path, state
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print("Skipping", path.name, exc)
    if paths:
        raise RuntimeError("No complete checkpoint. Inspect Drive before restarting.")
    return None, None


class EpochGuard(TrainerCallback):
    def __init__(self, deadline):
        self.deadline = deadline
        self.longest = 0

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.start = time.monotonic()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            state.log_history[-1].update(
                train_seconds=time.monotonic() - self.start,
                micro_batch=args.per_device_train_batch_size,
            )

    def on_save(self, args, state, control, **kwargs):
        directory = Path(args.output_dir)
        path = directory / f"checkpoint-{state.global_step}"
        saved = validate_checkpoint(path)
        write(path / "complete.json", hashes(path))
        frame = history(saved)
        frame.to_csv(directory / "history.csv", index=False)
        plot(frame, directory / "curves.png")
        now = time.monotonic()
        self.longest = max(self.longest, now - self.start)
        print(frame.tail(1).to_string(index=False), flush=True)
        if (
            not finished(saved)
            and time.time() + 1.5 * self.longest + 120 >= self.deadline
        ):
            print("Pausing after verified epoch checkpoint", flush=True)
            control.should_training_stop = True


def plot(frame, path):
    import matplotlib.pyplot as plt

    fig, (loss, score) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for field, label in (("loss", "Training"), ("eval_loss", "Validation")):
        loss.plot(frame.epoch, frame[field], "o-", label=label)
    loss.legend()
    loss.set(xlabel="Epoch", ylabel="Cross-entropy")
    score.plot(frame.epoch, frame.eval_macro_f1, "o-", color="#13745D")
    score.set(xlabel="Epoch", ylabel="Validation macro F1")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def finish(directory, state):
    if not finished(state):
        print("Paused. Reconnect and use the resume cell.")
        return
    frame = history(state)
    best = Path(state["best_model_checkpoint"])
    selected = frame.loc[frame.step.eq(state["best_global_step"])].iloc[0]
    if selected.eval_macro_f1 != frame.eval_macro_f1.max():
        raise ValueError("Best checkpoint mismatch")
    frame.to_csv(directory / "history.csv", index=False)
    plot(frame, directory / "curves.png")
    write(
        directory / "validation.json",
        dict(
            best=selected.to_dict(),
            best_checkpoint=best.name,
            stop="epoch limit"
            if state["global_step"] == state["max_steps"]
            else "early stopping",
        ),
    )
    items = {
        p.name: p
        for p in directory.iterdir()
        if p.suffix in {".json", ".csv", ".png"} and p.name != "fingerprints.json"
    }
    for name in (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
        "added_tokens.json",
    ):
        if (best / name).exists():
            items["best/" + name] = best / name
    write(
        directory / "fingerprints.json",
        {name: sha(file) for name, file in items.items()},
    )
    items["fingerprints.json"] = directory / "fingerprints.json"
    temp = directory / "results.partial"
    with ZipFile(temp, "w", compression=ZIP_STORED) as archive:
        for name, file in items.items():
            archive.write(file, name)
    with ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise ValueError("Result archive verification failed")
    temp.replace(directory / "results.zip")
    print(read(directory / "validation.json"), directory / "results.zip", flush=True)


def configuration():
    return dict(
        model=ft.MODEL,
        revision=ft.REVISION,
        splits=ft.SPLITS,
        labels=ft.label_config(),
        max_length=LIMIT,
        padding="dynamic",
        effective_batch=32,
        eval_batch=32,
        loss="unweighted cross entropy",
        patience=3,
        full_finetuning=True,
        implementation={
            p.name: sha(p)
            for p in (
                Path(__file__),
                Path(ft.__file__),
                ft.PROJECT_ROOT / "requirements-transformer.txt",
            )
        },
    )


def run_dir(base):
    key = hashlib.sha256(
        json.dumps(configuration(), sort_keys=True).encode()
    ).hexdigest()
    return base / ("distilbert-" + key[:16])


def prepare_resume(path, state, micro, temp):
    if path is None or state.get("train_batch_size") == micro:
        return path
    # Trainer restores the saved physical batch before constructing the loader.
    copy = temp / path.name
    copy.mkdir()
    for name in FILES:
        if name != "trainer_state.json":
            (copy / name).symlink_to((path / name).resolve())
    write(copy / "trainer_state.json", dict(state, train_batch_size=micro))
    return copy


def run(base, mode, deadline):
    from tempfile import TemporaryDirectory

    directory = run_dir(base)
    if mode != "start" and not directory.exists():
        raise FileNotFoundError("No matching Drive run")
    directory.mkdir(parents=True, exist_ok=True)
    print("Drive run", directory, flush=True)
    path, state = latest(directory)
    if state and finished(state):
        finish(directory, state)
        return
    if mode == "finish":
        raise RuntimeError("Training is incomplete")
    if mode == "resume" and not path:
        raise RuntimeError("No saved epoch to resume")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability()[0] < 7:
        raise RuntimeError("Select one FP16-capable GPU")
    device = torch.cuda.get_device_properties(0)
    free = shutil.disk_usage(directory).free / 2**30
    info = dict(
        python=platform.python_version(),
        packages={
            k: version(k)
            for k in (
                "torch",
                "transformers",
                "accelerate",
                "tokenizers",
                "numpy",
                "pandas",
                "pyarrow",
                "scikit-learn",
                "safetensors",
            )
        },
        cuda=torch.version.cuda,
        gpu=device.name,
        memory_GiB=device.total_memory / 2**30,
        drive_free_GiB=free,
    )
    print(info, flush=True)
    if free < 5:
        raise RuntimeError(
            "Reserve at least 5 GiB on Drive for checkpoints and results"
        )
    train, valid = ft.load_splits()
    print("Verified", ft.SPLITS, "77 labels, disjoint IDs and groups", flush=True)
    write(directory / "labels.json", ft.label_config())
    settings = directory / "micro.json"
    micro = read(settings) if settings.exists() else 32
    if micro not in (32, 16, 8, 4, 2, 1):
        raise ValueError("Invalid physical batch")
    args = ft.training_args(directory, fp16=True)
    args.per_device_train_batch_size = micro
    args.gradient_accumulation_steps = 32 // micro
    info.update(micro_batch=micro, accumulation=args.gradient_accumulation_steps)
    write(directory / f"runtime-{time.time_ns()}.json", info)
    tokenizer = ft.tokenizer_for_revision()
    try:
        trainer = ft.build_trainer(
            args,
            tokenizer,
            ft.encode(train, tokenizer, LIMIT),
            ft.encode(valid, tokenizer, LIMIT),
            metrics=metrics,
        )
        assert trainer.model.config.id2label == ft.label_config()["id2label"]
        assert trainer.accelerator.scaler is not None
        assert all(p.requires_grad for p in trainer.model.parameters())
        write(
            directory / "training.json", dict(configuration(), arguments=args.to_dict())
        )
        trainer.add_callback(EpochGuard(deadline))
        with TemporaryDirectory() as temp:
            start = prepare_resume(path, state, micro, Path(temp))
            if time.time() + 300 >= deadline:
                raise RuntimeError("Insufficient session time to begin another epoch")
            print(
                "Resume",
                path,
                "batch",
                micro,
                "accumulation",
                args.gradient_accumulation_steps,
                flush=True,
            )
            trainer.train(resume_from_checkpoint=str(start) if start else None)
    except torch.cuda.OutOfMemoryError:
        if micro == 1:
            raise
        write(settings, micro // 2)
        print(
            "CUDA OOM. Retrying in a fresh process with batch", micro // 2, flush=True
        )
        sys.exit(75)
    _, state = latest(directory)
    finish(directory, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("start", "resume", "finish"))
    parser.add_argument("base", type=Path)
    parser.add_argument("deadline", type=float)
    options = parser.parse_args()
    run(options.base, options.mode, options.deadline)

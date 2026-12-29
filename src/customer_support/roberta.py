"""Run one independent RoBERTa configuration per Colab worker process."""

import argparse
import hashlib
import json
import shutil
import time
from importlib.metadata import version
from pathlib import Path

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    set_seed,
)

from customer_support import finetune as run
from customer_support import transformer as ft

MODEL = "FacebookAI/roberta-base"
REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
GRID = [(lr, batch) for lr in (2e-5, 1e-5, 3e-5) for batch in (16, 32)]


def arguments(directory, index, *, fp16):
    lr, batch = GRID[index]
    args = ft.training_args(directory, fp16=fp16)
    args.learning_rate = lr
    args.per_device_train_batch_size = 8
    args.gradient_accumulation_steps = batch // 8
    args.per_device_eval_batch_size = 16
    args.save_total_limit = 2
    return args


def configuration(index):
    lr, batch = GRID[index]
    return dict(
        model=MODEL,
        revision=REVISION,
        learning_rate=lr,
        effective_batch=batch,
        physical_batch=8,
        max_length=128,
        loss="unweighted cross entropy",
        splits=ft.SPLITS,
        labels=ft.label_config(),
        implementation={
            p.name: run.sha(p)
            for p in (
                Path(__file__),
                Path(ft.__file__),
                Path(run.__file__),
                ft.PROJECT_ROOT / "requirements-transformer.txt",
            )
        },
    )


def directory_for(root, index):
    key = hashlib.sha256(
        json.dumps(configuration(index), sort_keys=True).encode()
    ).hexdigest()
    return root / f"roberta-{index}-{key[:16]}"


class Guard(run.EpochGuard):
    def __init__(self, deadline, session):
        super().__init__(deadline)
        self.session = session
        self.begin = time.monotonic()

    def record(self, complete):
        run.write(
            self.session,
            dict(
                seconds=time.monotonic() - self.begin,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                complete=complete,
            ),
        )

    def on_save(self, args, state, control, **kwargs):
        super().on_save(args, state, control, **kwargs)
        self.record(False)
        if shutil.disk_usage(args.output_dir).free < 2.5 * 2**30:
            control.should_training_stop = True


def finish(directory, state):
    frame = run.history(state)
    best = Path(state["best_model_checkpoint"])
    selected = frame.loc[frame.step.eq(state["best_global_step"])].iloc[0]
    if selected.eval_macro_f1 != frame.eval_macro_f1.max():
        raise ValueError("Unexpected best epoch")
    sessions = [run.read(p) for p in directory.glob("session-*.json")]
    frame.to_csv(directory / "history.csv", index=False)
    output = directory / "best"
    output.mkdir(exist_ok=True)
    for name in (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "merges.txt",
        "vocab.json",
        "added_tokens.json",
    ):
        if (best / name).exists():
            shutil.copyfile(best / name, output / name)
            if run.sha(output / name) != run.sha(best / name):
                raise ValueError("Best model copy failed")
    if not {
        "model.safetensors",
        "tokenizer.json",
        "config.json",
        "tokenizer_config.json",
    } <= {p.name for p in output.iterdir()}:
        raise ValueError("Incomplete inference package")
    run.write(
        directory / "result.json",
        dict(
            best=selected.to_dict(),
            epochs=len(frame),
            training_seconds=float(frame.train_seconds.sum()),
            elapsed_seconds=sum(s["seconds"] for s in sessions),
            timing_complete=bool(sessions) and all(s["complete"] for s in sessions),
            peak_allocated_bytes=max(s["peak_allocated_bytes"] for s in sessions),
            peak_reserved_bytes=max(s["peak_reserved_bytes"] for s in sessions),
            files={p.name: run.sha(p) for p in output.iterdir()},
        ),
    )
    # Reclaim only this completed worker's verified, redundant Drive checkpoints.
    for path in directory.glob("checkpoint-*"):
        if (
            path.name.removeprefix("checkpoint-").isdigit()
            and (path / "complete.json").exists()
            and not path.is_symlink()
        ):
            shutil.rmtree(path)


def worker(root, index, deadline):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability()[0] < 7:
        raise RuntimeError("One FP16-capable GPU required")
    directory = directory_for(root, index)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "result.json").exists():
        return
    # The shared epoch guard uses the optimizer update count for this worker only.
    run.STEPS = (ft.SPLITS["train"][0] + GRID[index][1] - 1) // GRID[index][1]
    checkpoint, state = run.latest(directory)
    if state and run.finished(state):
        finish(directory, state)
        return
    if shutil.disk_usage(directory).free < (6 if not checkpoint else 3) * 2**30:
        raise RuntimeError("Insufficient Drive space for checkpoint rotation")
    train, valid = ft.load_splits()
    args = arguments(directory, index, fp16=True)
    config = configuration(index)
    config.update(
        arguments=args.to_dict(),
        gpu=torch.cuda.get_device_name(),
        versions={k: version(k) for k in ("torch", "transformers", "accelerate")},
    )
    if checkpoint:
        old = run.read(directory / "training.json")
        if old["versions"] != config["versions"]:
            raise RuntimeError("Restore the original runtime versions before resuming")
    else:
        run.write(directory / "training.json", config)
    set_seed(42)
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, **ft.label_config()
    )
    model.requires_grad_(True)
    trainer = Trainer(
        model=model,
        args=args,
        processing_class=tokenizer,
        train_dataset=ft.encode(train, tokenizer, 128),
        eval_dataset=ft.encode(valid, tokenizer, 128),
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=run.metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    if (
        trainer.accelerator.scaler is None
        or model.config.id2label != ft.label_config()["id2label"]
    ):
        raise RuntimeError("Unexpected precision or labels")
    if time.time() + 300 >= deadline:
        return
    guard = Guard(deadline, directory / f"session-{time.time_ns()}.json")
    trainer.add_callback(guard)
    guard.record(False)
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    guard.record(True)
    _, state = run.latest(directory)
    if run.finished(state):
        finish(directory, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("index", type=int, choices=range(len(GRID)))
    parser.add_argument("deadline", type=float)
    cli = parser.parse_args()
    worker(cli.root, cli.index, cli.deadline)

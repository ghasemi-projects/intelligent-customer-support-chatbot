"""Frozen BANKING77 inputs and DistilBERT fine-tuning settings."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from customer_support.data.loader import PROJECT_ROOT, banking77_config
from customer_support.data.preparation import normalize_input
from customer_support.data.splitting import official_mapping

MODEL = "distilbert/distilbert-base-uncased"
REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
SPLITS = {
    "train": (7999, "56d7e275373a685da523dfc632a8c6714011ba6ce830b853a3f08185f1e1ebda"),
    "validation": (
        1000,
        "02c1fd699e03624e399f153c00e730dbb5516a6a89c95e6a61d2cf56a943a774",
    ),
}


def label_config():
    mapping = official_mapping(dict(enumerate(banking77_config()["labels"])))
    return {
        "id2label": {int(i): name for i, name in mapping["id_to_intent"].items()},
        "label2id": mapping["intent_to_id"],
        "problem_type": "single_label_classification",
    }


def load_splits(folder=PROJECT_ROOT / "data/processed/banking77"):
    labels = label_config()["label2id"]
    frames = {}
    for role, (size, fingerprint) in SPLITS.items():
        raw = (folder / f"transformer_{role}.parquet").read_bytes()
        if hashlib.sha256(raw).hexdigest() != fingerprint:
            raise ValueError(f"Fingerprint mismatch for {role}")
        frame = pd.read_parquet(BytesIO(raw))
        if (
            len(frame) != size
            or frame.isna().any().any()
            or not frame.row_id.is_unique
            or not frame.transformer.eq(role).all()
            or not frame.allocation.eq("model").all()
            or set(frame.label) != set(range(77))
            or not frame.intent.map(labels).equals(frame.label)
            or not frame.text.map(normalize_input).equals(frame.model_input)
        ):
            raise ValueError(f"Invalid {role} records")
        frames[role] = frame
    train, valid = frames["train"], frames["validation"]
    for field in ("row_id", "group"):
        if not set(train[field]).isdisjoint(valid[field]):
            raise ValueError(f"Shared {field}")
    return train, valid


def tokenizer_for_revision():
    from transformers import AutoTokenizer

    local = PROJECT_ROOT / ".cache" / REVISION
    if local.is_dir():
        expected = {
            "config.json": "69c94b0222d5d1f4b0ad027ca7416cdafb98378cbbb8305d0bf47c9365c60c83",
            "tokenizer.json": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
            "tokenizer_config.json": "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10",
            "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
        }
        for name, fingerprint in expected.items():
            if hashlib.sha256((local / name).read_bytes()).hexdigest() != fingerprint:
                raise ValueError(f"Unexpected tokenizer file: {name}")
        return AutoTokenizer.from_pretrained(local, local_files_only=True)
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True)


def length_report(train, tokenizer):
    if not train.transformer.eq("train").all():
        raise ValueError("Expected training records only")
    tokens = tokenizer(
        train.model_input.tolist(),
        truncation=False,
        padding=False,
        return_length=True,
        add_special_tokens=True,
    )
    lengths = pd.Series(tokens["length"])
    stats = lengths.describe(percentiles=[0.5, 0.9, 0.95, 0.99])
    coverage = pd.DataFrame(
        [
            {
                "limit": n,
                "truncated": int((lengths > n).sum()),
                "coverage_pct": 100 * (lengths <= n).mean(),
                "tokens_removed": int((lengths - n).clip(lower=0).sum()),
            }
            for n in (64, 128)
        ]
    ).set_index("limit")
    return stats, coverage


def encode(rows, tokenizer, limit):
    encoded = tokenizer(
        rows.model_input.tolist(), truncation=True, max_length=limit, padding=False
    )
    return [
        dict(input_ids=ids, attention_mask=mask, labels=int(label))
        for ids, mask, label in zip(
            encoded["input_ids"], encoded["attention_mask"], rows.label, strict=True
        )
    ]


def macro_f1(prediction):
    from sklearn.metrics import f1_score

    return {
        "macro_f1": f1_score(
            prediction.label_ids,
            np.argmax(prediction.predictions, axis=-1),
            labels=range(77),
            average="macro",
            zero_division=0,
        )
    }


def training_args(directory, *, fp16):
    from transformers import TrainingArguments

    return TrainingArguments(
        output_dir=str(directory),
        optim="adamw_torch",
        learning_rate=3e-5,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        logging_strategy="epoch",
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        num_train_epochs=15,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="linear",
        max_grad_norm=1.0,
        seed=42,
        data_seed=42,
        fp16=fp16,
        bf16=False,
        use_cpu=not fp16,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_only_model=False,
        restore_callback_states_from_checkpoint=True,
        save_safetensors=True,
        save_total_limit=3,
        report_to="none",
    )


def resume_path(directory, *, fp16):
    """Refuse partial checkpoints to avoid silently restarting a run."""
    checkpoints = sorted(
        Path(directory).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1])
    )
    if not checkpoints:
        return None
    latest = checkpoints[-1]
    files = [
        "model.safetensors",
        "config.json",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
        "training_args.bin",
    ]
    if fp16:
        files.append("scaler.pt")
    if any(
        not (latest / name).is_file() or not (latest / name).stat().st_size
        for name in files
    ):
        raise ValueError(f"Incomplete checkpoint: {latest}")
    state = json.loads((latest / "trainer_state.json").read_text(encoding="utf-8"))
    if (
        state.get("global_step") != int(latest.name.split("-")[-1])
        or state.get("epoch") is None
    ):
        raise ValueError("Checkpoint progress mismatch")
    return str(latest)


def build_trainer(args, tokenizer, train, valid, *, metrics=macro_f1):
    """Construct the full fine-tuning run only after GPU approval."""
    from transformers import (
        AutoModelForSequenceClassification,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        Trainer,
        set_seed,
    )

    set_seed(args.seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, **label_config()
    )
    model.requires_grad_(True)
    return Trainer(
        model=model,
        args=args,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        train_dataset=train,
        eval_dataset=valid,
        compute_metrics=metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

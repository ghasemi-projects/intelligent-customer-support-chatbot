"""Offline checks for frozen splits and optional Transformer dependencies."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from customer_support import transformer as ft


def test_split_contract(tmp_path, monkeypatch):
    labels = ft.label_config()
    assert labels["id2label"] == dict(enumerate(ft.banking77_config()["labels"]))
    assert all(labels["label2id"][v] == k for k, v in labels["id2label"].items())

    def write(role, offset, **changes):
        rows = pd.DataFrame(
            dict(
                row_id=range(offset, offset + 77),
                group=range(offset, offset + 77),
                label=range(77),
                intent=list(labels["id2label"].values()),
                transformer=role,
                allocation="model",
                text="Can't pay $20!",
                model_input="Can't pay $20!",
            )
        ).assign(**changes)
        path = tmp_path / f"transformer_{role}.parquet"
        rows.to_parquet(path, index=False)
        monkeypatch.setitem(
            ft.SPLITS, role, (77, hashlib.sha256(path.read_bytes()).hexdigest())
        )

    write("train", 0)
    write("validation", 77)
    assert list(map(len, ft.load_splits(tmp_path))) == [77, 77]
    write("validation", 77, group=0)
    with pytest.raises(ValueError, match="Shared group"):
        ft.load_splits(tmp_path)
    write("validation", 77, label=list(reversed(range(77))))
    with pytest.raises(ValueError, match="Invalid"):
        ft.load_splits(tmp_path)
    (tmp_path / "transformer_train.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Fingerprint"):
        ft.load_splits(tmp_path)


def test_tokenization_and_dynamic_padding(tmp_path):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "not", "$", "20", "!"])
    )
    tokenizer = transformers.DistilBertTokenizerFast(vocab_file=str(vocab))
    rows = pd.DataFrame(
        {"model_input": ["not $20!", "not"], "label": [1, 2], "transformer": "train"}
    )
    stats, report = ft.length_report(rows, tokenizer)
    assert stats["max"] == 6 and report.truncated.sum() == 0
    data = ft.encode(rows, tokenizer, 64)
    assert tokenizer.convert_ids_to_tokens(data[0]["input_ids"])[1:-1] == [
        "not",
        "$",
        "20",
        "!",
    ]
    batch = transformers.DataCollatorWithPadding(tokenizer)(data)
    assert batch["input_ids"].shape == (2, 6)
    assert batch["attention_mask"].sum(dim=1).tolist() == [6, 3]
    assert batch["labels"].tolist() == [1, 2]
    with pytest.raises(ValueError, match="training"):
        ft.length_report(rows.assign(transformer="validation"), tokenizer)


def test_training_setup(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    args = ft.training_args(tmp_path, fp16=False)
    assert args.optim == "adamw_torch" and args.lr_scheduler_type == "linear"
    assert (
        args.learning_rate,
        args.weight_decay,
        args.warmup_ratio,
        args.max_grad_norm,
    ) == (3e-5, 0.01, 0.1, 1.0)
    assert (
        args.per_device_train_batch_size,
        args.per_device_eval_batch_size,
        args.num_train_epochs,
        args.seed,
    ) == (32, 32, 15, 42)
    assert args.eval_strategy == args.save_strategy == "epoch"
    assert args.load_best_model_at_end and args.metric_for_best_model == "macro_f1"
    assert args.restore_callback_states_from_checkpoint and not args.save_only_model
    assert ft.macro_f1(
        SimpleNamespace(label_ids=list(range(77)), predictions=np.eye(77))
    ) == {"macro_f1": 1.0}


def test_resume_requires_scaler_and_progress(tmp_path):
    assert ft.resume_path(tmp_path, fp16=True) is None
    d = tmp_path / "checkpoint-250"
    d.mkdir()
    for name in (
        "config.json",
        "model.safetensors",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "training_args.bin",
    ):
        (d / name).write_bytes(b"x")
    (d / "trainer_state.json").write_text('{"global_step":250,"epoch":1}')
    with pytest.raises(ValueError, match="Incomplete"):
        ft.resume_path(tmp_path, fp16=True)
    (d / "scaler.pt").write_bytes(b"x")
    assert ft.resume_path(tmp_path, fp16=True) == str(d)

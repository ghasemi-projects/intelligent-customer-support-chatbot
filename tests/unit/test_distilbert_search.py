"""CPU-only checks for the fixed search and validation objective."""

from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

import torch

from customer_support import distilbert_search as search


def test_weights_and_validation_loss():
    frame = pd.DataFrame(
        dict(label=[0] * 7923 + list(range(1, 77)), transformer="train")
    )
    w = search.weights(frame)
    assert len(w) == 77 and float(w[1]) == pytest.approx(7999 / 77)
    with pytest.raises(ValueError):
        search.weights(frame.assign(transformer="validation"))
    model = SimpleNamespace(training=True)
    outputs = SimpleNamespace(logits=torch.tensor([[3.0, 0.0], [3.0, 0.0]]))
    labels = torch.tensor([0, 1])
    loss = search.loss_function(model, w[:2])
    weighted = loss(outputs, labels)
    model.training = False
    assert weighted > loss(outputs, labels)
    torch.testing.assert_close(
        loss(outputs, labels), torch.nn.functional.cross_entropy(outputs.logits, labels)
    )


def test_queue(tmp_path, monkeypatch):
    assert set(search.GRID) == {
        (lr, flag) for lr in (2, 3, 5) for flag in (True, False)
    }
    monkeypatch.setattr(search, "search_root", lambda base: tmp_path)
    monkeypatch.setattr(search, "reference", lambda base: None)
    monkeypatch.setattr(search, "compare", lambda *a: None)
    calls = []

    def invoke(cmd, check):
        assert check and float(cmd[-3]) == deadline
        index = int(cmd[-1])
        calls.append(index)
        directory = tmp_path / search.name(index)
        directory.mkdir()
        (directory / "result.json").write_text("{}")

    monkeypatch.setattr(search.subprocess, "run", invoke)
    search.schedule(tmp_path, 0)
    assert not calls
    deadline = search.time.time() + 1000
    search.schedule(tmp_path, deadline)
    search.schedule(tmp_path, deadline)
    assert calls == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        search.candidate(tmp_path, 0, deadline)


def test_ranking_only_completed(tmp_path):
    pytest.importorskip("matplotlib")
    frame = pd.DataFrame(
        [dict(epoch=1, loss=0.5, eval_loss=0.4, eval_macro_f1=0.8, train_seconds=40)]
    )
    best = {"eval_" + key: 0.8 for key in search.SCORES}
    initial = (frame, dict(stop="early stopping", best=dict(best, epoch=1)))
    folder = tmp_path / search.name(2)
    folder.mkdir()
    frame.assign(eval_macro_f1=0.9).to_csv(folder / "history.csv", index=False)
    search.run.write(
        folder / "result.json",
        dict(
            stop="epoch limit",
            best=dict(best, epoch=1, eval_macro_f1=0.9),
            seconds=65,
            exact=True,
        ),
    )
    search.compare(tmp_path, initial)
    table = pd.read_csv(tmp_path / "comparison.csv")
    assert len(table) == 6 and table["rank"].count() == 2
    assert table.configuration.iloc[0] == search.name(2)
    assert pd.isna(table.elapsed_seconds.iloc[1])

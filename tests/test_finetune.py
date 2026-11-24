"""Day 18's local half with a fake Kaggle: pulled logits are scored against the baseline, stored
write-once, and the keep-or-drop decision is written down."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import small_model.finetune as ft
from small_model.registry import ModelRegistry


def test_softmax_rows_sum_to_one():
    p = ft.softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(p.sum(axis=1), 1) and p[0].argmax() == 2


def fake_week(week: int, gain_rows: int, eval_ids, gold, classes):
    """Logits that are wrong on the first `gain_rows` eval tickets, right on the rest."""
    logits = np.zeros((len(eval_ids), len(classes)), dtype=np.float16)
    for i, g in enumerate(gold):
        wrong = [c for c in classes if c != g][0]
        logits[i, classes.index(g if i >= gain_rows else wrong)] = 5.0
    return logits


def test_pull_scores_records_and_decides(tmp_path, monkeypatch):
    eval_ids = [f"e{i}" for i in range(10)]
    classes = ["a", "b"]
    gold = ["a", "b"] * 5
    splits = {"eval_weekly": eval_ids, "drift_intents": []}
    (tmp_path / "data" / "splits").mkdir(parents=True)
    (tmp_path / "data" / "splits" / "splits.json").write_text(json.dumps(splits))
    db = tmp_path / "runs" / "calls.db"
    db.parent.mkdir(parents=True)

    class T:
        def __init__(self, intent):
            self.intent = intent

    class Sets:
        def __init__(self, *a):
            pass

        def sets(self, run_id):
            return [{"week": w, "variant": "full", "sha256": f"h{w}"} for w in (1, 2)]

    reg = ModelRegistry(db)
    for w, acc in ((1, 0.8), (2, 0.8)):
        reg.save(
            run_id="r",
            week=w,
            variant="full",
            kind="baseline",
            path="p",
            sha256="x",
            train_set_sha256=f"h{w}",
            training={},
            metrics={"accuracy": acc, "drift_accuracy": None},
        )
    out = tmp_path / "kaggle_out"

    def fake_kaggle(*args, capture=True):
        if args[:2] == ("kernels", "status"):
            return 'status "KernelWorkerStatus.COMPLETE"'
        if args[:2] == ("kernels", "output"):
            d = Path(args[-1])
            d.mkdir(parents=True)
            weeks = []
            for w, wrong in ((1, 3), (2, 0)):  # week 1: 70%, week 2: 100%
                np.savez_compressed(
                    d / f"week{w}.npz",
                    ticket_ids=np.array(eval_ids),
                    classes=np.array(classes),
                    logits=fake_week(w, wrong, eval_ids, gold, classes),
                )
                weeks.append(
                    {
                        "week": w,
                        "train_rows": 100,
                        "train_seconds": 60.0,
                        "gpu": "T4",
                        "train_set_sha256": f"h{w}",
                    }
                )
            (d / "summary.json").write_text(json.dumps({"hyperparameters": {}, "weeks": weeks}))
            return ""
        raise AssertionError(args)

    monkeypatch.setattr(ft, "ROOT", tmp_path)
    monkeypatch.setattr(ft, "WORK", out)
    monkeypatch.setattr(ft, "kaggle", fake_kaggle)
    monkeypatch.setattr(ft, "username", lambda: "me")
    monkeypatch.setattr(
        ft,
        "settings",
        lambda: {
            "kernel": "k",
            "model": "m",
            "epochs": 1,
            "lr": 1e-5,
            "batch_size": 8,
            "min_gain": 0.02,
        },
    )
    monkeypatch.setattr(
        ft, "load_all", lambda: {e: T(g) for e, g in zip(eval_ids, gold, strict=True)}
    )
    monkeypatch.setattr(ft, "TrainSetStore", Sets)
    monkeypatch.setattr(ft, "ModelRegistry", lambda: ModelRegistry(db))

    assert ft.pull("r") == 0
    got = ModelRegistry(db).get("r", 2, "full", "finetune")
    assert got["metrics"]["accuracy"] == 1.0
    assert ModelRegistry(db).get("r", 1, "full", "finetune")["metrics"]["accuracy"] == 0.7
    assert (tmp_path / got["path"]).exists()
    doc = (tmp_path / "docs" / "decisions" / "day18-encoder.md").read_text()
    assert "KEEP the fine-tuned encoder" in doc and "+20.0 points" in doc

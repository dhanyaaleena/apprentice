"""Baseline small model with a fake embedder: trains on train rows only, saves write-once
without pickle, and the eval scoring counts unseen intents."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from small_model.baseline import LinearModel, file_hash, train
from small_model.evaluate import score
from small_model.registry import ModelRegistry

WORDS = {"card": 0, "pin": 1, "transfer": 2}


class FakeEmbedder:
    model = "fake"

    def encode(self, texts):
        out = np.zeros((len(texts), 3), dtype=np.float32)
        for i, t in enumerate(texts):
            for w, j in WORDS.items():
                if w in t:
                    out[i, j] = 1.0
        return out


def rows():
    out = []
    for i in range(10):
        out.append({"text": f"card {i}", "label": "card_arrival", "split": "train"})
        out.append({"text": f"pin {i}", "label": "change_pin", "split": "train"})
    out.append({"text": "transfer", "label": "transfer_timing", "split": "calib"})  # held out
    return out


def test_trains_on_train_rows_only_and_predicts():
    m, facts = train(rows(), FakeEmbedder(), c=10.0)
    assert facts["train_rows"] == 20 and m.classes == ["card_arrival", "change_pin"]
    pred, conf = m.predict(FakeEmbedder().encode(["my card", "new pin"]))
    assert pred == ["card_arrival", "change_pin"] and (conf > 0.8).all()


def test_save_is_write_once_and_round_trips(tmp_path: Path):
    m, _ = train(rows(), FakeEmbedder())
    path = tmp_path / "baseline-week1.npz"
    digest = m.save(path)
    assert digest == file_hash(path)
    with pytest.raises(FileExistsError):
        m.save(path)
    back = LinearModel.load(path)
    x = FakeEmbedder().encode(["card", "pin"])
    assert back.classes == m.classes and back.embedder == "fake"
    assert np.allclose(back.scores(x), m.scores(x))


def test_score_counts_unseen_and_drift():
    gold = ["card_arrival", "change_pin", "new_intent", "new_intent"]
    pred = ["card_arrival", "card_arrival", "change_pin", "card_arrival"]
    conf = np.array([0.95, 0.6, 0.95, 0.4])
    s = score(gold, pred, conf, drift={"new_intent"}, known={"card_arrival", "change_pin"})
    assert s["accuracy"] == 0.25 and s["drift_tickets"] == 2 and s["drift_accuracy"] == 0.0
    assert s["unseen_tickets"] == 2 and s["unseen_confident"] == 1
    assert s["per_intent"]["change_pin"] == 0.0


def test_registry(tmp_path: Path):
    reg = ModelRegistry(tmp_path / "calls.db")
    reg.save(
        run_id="r",
        week=1,
        variant="full",
        kind="baseline",
        path="p",
        sha256="h",
        train_set_sha256="t",
        training={"train_rows": 3},
        metrics={"accuracy": 0.5},
    )
    reg.save(
        run_id="r",
        week=1,
        variant="full",
        kind="baseline",
        path="p2",
        sha256="h2",
        train_set_sha256="t",
        training={},
        metrics={},
    )  # never overwritten
    got = reg.get("r", 1, "full", "baseline")
    assert got["path"] == "p" and got["metrics"]["accuracy"] == 0.5
    assert reg.get("r", 2, "full", "baseline") is None


def test_dashboard_lists_models(tmp_path: Path):
    from small_model.dataset import TrainSetStore
    from ui.small_model_view import train_sets_overview

    db = tmp_path / "runs" / "calls.db"
    db.parent.mkdir()
    TrainSetStore(db)
    import json
    import sqlite3

    with sqlite3.connect(db) as c:
        c.execute(
            "INSERT INTO train_sets (ts, run_id, week, variant, path, sha256, min_conf, "
            "holdout_rate, stats_json) VALUES (0, 'r', 1, 'full', 'x.parquet', 'h', 0.9, "
            "0.2, ?)",
            (json.dumps({"rows": 1}),),
        )
    ModelRegistry(db).save(
        run_id="r",
        week=1,
        variant="full",
        kind="baseline",
        path="p",
        sha256="h",
        train_set_sha256="h",
        training={"train_rows": 1},
        metrics={"accuracy": 0.7, "per_intent": {"a": 1.0}},
    )
    d = train_sets_overview(tmp_path, "r")
    assert len(d["models"]) == 1 and d["models"][0]["metrics"] == {"accuracy": 0.7}

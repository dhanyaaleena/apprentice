"""Routing: temperature scaling, the 0.5-point threshold rule, mixing, decisions, write-once."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from small_model.router import (
    Router,
    SmallModel,
    apply_temperature,
    choose_threshold,
    fit_temperature,
    softmax,
)


def test_router_records_reach_the_dashboard(tmp_path: Path):
    import json
    import sqlite3

    from small_model.dataset import TrainSetStore
    from small_model.run_router import RouterStore
    from ui.small_model_view import train_sets_overview

    db = tmp_path / "runs" / "calls.db"
    db.parent.mkdir()
    TrainSetStore(db)
    with sqlite3.connect(db) as c:
        c.execute(
            "INSERT INTO train_sets (ts, run_id, week, variant, path, sha256, min_conf, "
            "holdout_rate, stats_json) VALUES (0, 'r', 1, 'full', 'x', 'h', 0.9, 0.2, ?)",
            (json.dumps({"rows": 1}),),
        )
    r = Router("combined", 1, 0.7, 0.5, calib={"coverage": 0.8, "heldout": {"coverage": 0.9}})
    RouterStore(db).save("r", r, "p.json", {"week": 2, "coverage": 0.85})
    (row,) = train_sets_overview(tmp_path, "r")["routers"]
    assert row["model"] == "combined" and row["calib"]["heldout"]["coverage"] == 0.9
    assert row["next_week"]["coverage"] == 0.85


def test_temperature_recovers_a_known_overconfidence():
    rng = np.random.default_rng(0)
    true_logits = rng.normal(size=(4000, 5)) * 2
    y = np.array([rng.choice(5, p=p) for p in softmax(true_logits)])
    overconfident = softmax(true_logits * 3)  # the same ranking, three times too sharp
    t = fit_temperature(overconfident, y)
    assert 2.6 < t < 3.4
    q = apply_temperature(overconfident, t)
    assert (q.argmax(1) == overconfident.argmax(1)).all()  # never changes the answer
    assert fit_temperature(overconfident, [-1] * 4000) == 1.0  # nothing it knows: no change


def test_threshold_takes_the_most_tickets_within_the_gap():
    conf = [0.99, 0.95, 0.9, 0.8, 0.6, 0.4]
    small = [True, True, True, True, False, False]
    large = [True, True, True, False, True, True]  # large: 5 of 6 right
    th = choose_threshold(conf, small, large, max_gap=0.005)
    # 0.8 and up to small, the rest to large: all 6 right, the most coverage that keeps >= 5/6
    assert th.threshold == 0.6 and th.coverage == pytest.approx(5 / 6)
    assert th.routed_accuracy == pytest.approx(5 / 6) and th.large_accuracy == pytest.approx(5 / 6)
    never = choose_threshold([0.9, 0.8], [False, False], [True, True])
    assert never.coverage == 0.0 and never.threshold == 1.01  # nothing qualifies: route none
    everything = choose_threshold([0.9, 0.2], [True, True], [False, True])
    assert everything.coverage == 1.0


def test_mix_and_decide(tmp_path: Path):
    ids = ["a", "b"]
    np.savez(
        tmp_path / "ft.npz",
        ticket_ids=np.array(ids),
        classes=np.array(["x", "y"]),
        logits=np.array([[4.0, 0.0], [0.0, 0.1]], dtype=np.float16),
    )
    sm = SmallModel("mpnet", logits=tmp_path / "ft.npz")
    r = Router("mpnet", 1, temperature=1.0, threshold=0.9)
    d = r.decide(sm, ids, ["", ""])
    assert d[0]["intent"] == "x" and d[0]["use_small"] and not d[1]["use_small"]
    with pytest.raises(KeyError):
        sm.probs(["zzz"], [""])
    r.save(tmp_path / "r.json")
    assert Router.load(tmp_path / "r.json") == r
    with pytest.raises(FileExistsError):
        r.save(tmp_path / "r.json")


def test_combined_weights_the_two_models(tmp_path: Path):
    from small_model.baseline import LinearModel

    np.savez(
        tmp_path / "ft.npz",
        ticket_ids=np.array(["a"]),
        classes=np.array(["x", "y"]),
        logits=np.array([[10.0, 0.0]], dtype=np.float16),
    )
    LinearModel(
        ["x", "y"], np.zeros((2, 3), np.float32), np.array([0.0, 10.0], np.float32), "fake"
    ).save(tmp_path / "b.npz")

    class E:
        model = "fake"

        def encode(self, texts):
            return np.zeros((len(texts), 3), np.float32)

    sm = SmallModel(
        "combined",
        baseline=tmp_path / "b.npz",
        logits=tmp_path / "ft.npz",
        weight=0.5,
        embedder=E(),
    )
    p = sm.probs(["a"], ["t"])[0]
    assert p == pytest.approx([0.5, 0.5], abs=1e-3)


def test_protected_intents_and_the_guard(tmp_path: Path):
    from small_model.router import protected_intents

    gold = ["x"] * 5 + ["y"] * 5 + ["z"] * 2
    small = ["y"] * 5 + ["y"] * 5 + ["y"] * 2  # loses every x and z ticket to y
    large = list(gold)
    # x: large clearly better with 5 tickets -> protected; z: too few tickets to judge
    assert protected_intents(gold, small, large, min_tickets=4) == ["x"]

    np.savez(
        tmp_path / "ft.npz",
        ticket_ids=np.array(["a", "b"]),
        classes=np.array(["x", "y", "z"]),
        logits=np.array([[1.0, 5.0, 0.0], [0.0, 5.0, 1.0]], dtype=np.float16),
    )
    sm = SmallModel("m", logits=tmp_path / "ft.npz")
    r = Router("guarded", 8, 1.0, 0.5, protect=["x"], protect_top_k=2)
    d = r.decide(sm, ["a", "b"], ["", ""])
    assert d[0]["guarded"] and not d[0]["use_small"]  # x is its runner-up guess
    assert not d[1]["guarded"] and d[1]["use_small"]
    th = choose_threshold([0.99, 0.98], [True, True], [False, False], allowed=[False, True])
    assert th.coverage == 0.5  # the guarded ticket stays with the large model

"""The week stream and the weekly summary. No API calls."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.trace import TraceStore
from sim.runner import ARMS, Arm, make_arm, week_summary
from sim.stream import weeks

REPO = Path(__file__).resolve().parents[1]
SPLITS = json.loads((REPO / "data/splits/splits.json").read_text())


def test_eight_weeks_with_both_drift_events():
    stream = weeks(SPLITS)
    assert [w.number for w in stream] == list(range(1, 9))
    assert all(len(w.ticket_ids) == 1000 for w in stream)
    assert [w.policy_version for w in stream] == ["v1"] * 5 + ["v2"] * 3
    assert [w.new_intents_live for w in stream] == [False] * 4 + [True] * 4
    assert "new intents" in stream[4].events[0] and stream[5].events == ("policy v2 takes effect",)
    assert all(not w.events for w in stream[:4] + stream[6:])


def test_subset_is_fixed_and_inside_each_week():
    a, b = weeks(SPLITS, per_week=100), weeks(SPLITS, per_week=100)
    assert [w.ticket_ids for w in a] == [w.ticket_ids for w in b]  # same for every arm and run
    for full, sub in zip(weeks(SPLITS), a, strict=True):
        assert len(sub.ticket_ids) == 100 and set(sub.ticket_ids) <= set(full.ticket_ids)
    assert len(weeks(SPLITS, per_week=100, only=3)) == 3


def test_frozen_arm_is_registered_and_learns_nothing():
    assert ARMS == ("frozen", "fast", "both")
    arm = make_arm("frozen", None, "r", 0)
    assert isinstance(arm, Arm) and arm.name == "frozen"
    week = weeks(SPLITS, per_week=10, only=1)[0]
    assert arm.before_week(week, None) is None
    assert arm.after_week(week, None, None, "r", []) is None


def test_week_summary(tmp_path: Path):
    store = TraceStore(tmp_path / "calls.db")
    week = weeks(SPLITS, per_week=4, only=5)[4]
    drift = set(SPLITS["drift_intents"])
    golds = [next(iter(sorted(drift))), "card_arrival", "card_arrival", "age_limit"]
    tops = [golds[0], "card_arrival", "card_delivery_estimate", "age_limit"]
    for tid, gold, top in zip(week.ticket_ids, golds, tops, strict=True):
        store.write(
            {
                "run_id": "r",
                "ticket_id": tid,
                "split": "stream",
                "week": 5,
                "message": "m",
                "gold_intent": gold,
                "guesses": [],
                "top_intent": top,
                "top_score": 0.9,
                "correct": gold == top,
                "in_top3": True,
                "reply": "ok",
                "cited": True,
                "action": "none",
                "action_safe": True,
                "cost_usd": 0.0002,
            }
        )
    w = week_summary(store, "r", week, drift)
    assert (w["tickets"], w["errors"], w["drift_tickets"]) == (4, 0, 1)
    assert w["accuracy"] == pytest.approx(0.75)
    assert w["drift_accuracy"] == 1.0 and w["other_accuracy"] == pytest.approx(2 / 3)
    assert w["cost_per_1000"] == pytest.approx(0.2)
    assert w["policy_version"] == "v1" and w["events"]


def test_simulation_view(tmp_path: Path):
    from ui.simulation import simulation_overview

    assert simulation_overview(tmp_path) == {"runs": []}
    run = tmp_path / "runs/sim-frozen-x"
    run.mkdir(parents=True)
    run.joinpath("weeks.json").write_text(
        json.dumps(
            {
                "run_id": "sim-frozen-x",
                "arm": "frozen",
                "model": "m",
                "per_week": 10,
                "seed": 0,
                "weeks": [
                    {"week": 1, "tickets": 10, "accuracy": 0.8},
                    {"week": 2, "tickets": 30, "accuracy": 0.9},
                ],
            }
        )
    )
    view = simulation_overview(tmp_path)
    assert view["runs"][0]["tickets"] == 40
    assert view["runs"][0]["mean_accuracy"] == pytest.approx(0.875)

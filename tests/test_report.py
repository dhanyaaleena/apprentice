"""Day 10 metrics: every number comes from records on disk. No API calls."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.trace import TraceStore
from eval.judge import GradeStore
from eval.report import COLUMNS, table, week_metrics
from eval.weekly import WeeklyEvalStore
from sim.reviewer import LabelStore


def test_week_metrics_from_every_source(tmp_path: Path):
    db = tmp_path / "calls.db"
    traces, exams, labels, grades = (
        TraceStore(db),
        WeeklyEvalStore(db),
        LabelStore(db),
        GradeStore(db),
    )
    stream = [  # (ticket, gold, top, calibrated, cost, latency)
        ("t1", "new_intent", "new_intent", 0.9, 0.0002, 2.0),
        ("t2", "new_intent", "other", 0.95, 0.0002, 3.0),  # confidently wrong on a new intent
        ("t3", "card_arrival", "card_arrival", 0.5, 0.0002, 4.0),
        ("t4", "card_arrival", "card_delivery_estimate", 0.4, 0.0002, 5.0),
    ]
    for tid, gold, top, cal, cost, lat in stream:
        traces.write(
            {
                "run_id": "r",
                "ticket_id": tid,
                "split": "stream",
                "week": 5,
                "message": "m",
                "gold_intent": gold,
                "guesses": [],
                "top_intent": top,
                "top_score": cal,
                "calibrated_score": cal,
                "correct": gold == top,
                "in_top3": True,
                "reply": "ok",
                "action": "none",
                "action_safe": True,
                "cost_usd": cost,
                "latency_s": lat,
                "policy_version": "v1",
            }
        )
    for i, ok in enumerate([True, True, True, False]):
        exams.save(
            {
                "run_id": "r",
                "week": 5,
                "ticket_id": f"e{i}",
                "gold_intent": "a",
                "top_intent": "a" if ok else "b",
                "top_score": 0.9,
                "calibrated_score": 0.75,
                "correct": int(ok),
                "cost_usd": 0.0,
                "error": None,
            }
        )
    labels.save(
        [
            {
                "run_id": "r",
                "week": 5,
                "ticket_id": "t4",
                "reason": "low_confidence",
                "agent_intent": "card_delivery_estimate",
                "agent_score": 0.4,
                "reviewer_intent": "card_arrival",
                "corrected": 1,
                "reviewer": "sim",
            }
        ]
    )
    grades.save(
        {
            "run_id": "r",
            "ticket_id": "t1",
            "week": 5,
            "policy_version": "v1",
            "grader": "judge",
            "verdict": "pass",
            "reason": "fine",
        }
    )

    w = week_metrics("r", 5, {"new_intent"}, db)
    assert w["eval_accuracy"] == 0.75 and w["eval_tickets"] == 4
    assert w["eval_ece"] == pytest.approx(0.0)  # says 75%, right 75%
    assert w["stream_accuracy"] == 0.5 and w["stream_tickets"] == 4
    assert w["answer_quality"] == 1.0 and w["answers_judged"] == 1
    assert w["cost_per_1000"] == pytest.approx(0.2)
    assert w["latency_p50_s"] == 3.0 and w["latency_p90_s"] == 5.0
    assert w["reviewed"] == 1 and w["review_precision"] == 1.0
    assert w["new_intent_tickets"] == 2 and w["new_intent_accuracy"] == 0.5
    assert w["new_intent_confidently_wrong"] == 0.5
    assert w["coverage"] == 0.0 and w["memory_updates_accepted"] is None


def test_empty_week_and_table():
    md = table([{"week": 1, "policy_version": "v1"}])
    assert md.count("|") == (len(COLUMNS) + 1) * 3 and "–" in md

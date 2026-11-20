from __future__ import annotations

import random
from pathlib import Path

import pytest

from agent.calibration import IsotonicCalibrator
from eval.metrics import (
    accuracy,
    expected_calibration_error,
    macro_f1,
    percentile,
    reliability,
)
from eval.run_eval import summarize


def test_accuracy_and_macro_f1():
    gold = ["a", "a", "a", "b"]
    pred = ["a", "a", "a", "a"]
    assert accuracy(gold, pred) == 0.75
    # a: P=3/4 R=1 F1=6/7; b: F1=0 -> macro 3/7. Rare "b" drags macro-F1 down.
    assert macro_f1(gold, pred) == pytest.approx(3 / 7)
    assert macro_f1(["a", "b"], ["a", "b"]) == 1.0


def test_percentile_nearest_rank():
    values = list(range(1, 11))
    assert percentile(values, 0.5) == 5
    assert percentile(values, 0.9) == 9
    assert percentile(values, 1.0) == 10
    assert percentile([], 0.9) is None


def test_ece_is_zero_when_confidence_matches_accuracy():
    scores = [0.8] * 10
    correct = [True] * 8 + [False] * 2
    assert expected_calibration_error(scores, correct) == pytest.approx(0.0)
    assert expected_calibration_error([0.9] * 10, [True] * 5 + [False] * 5) == pytest.approx(0.4)


def test_reliability_bins_include_one():
    bins = reliability([1.0, 0.95, 0.05], [True, True, False], bins=10)
    assert bins[-1]["n"] == 2 and bins[0]["n"] == 1


def test_isotonic_is_monotone_and_fixes_overconfidence():
    rng = random.Random(0)
    # A model that says 0.9 but is right only 60% of the time, and says 0.5 when right 40%.
    scores = [0.9] * 200 + [0.5] * 200
    correct = [rng.random() < 0.6 for _ in range(200)] + [rng.random() < 0.4 for _ in range(200)]
    cal = IsotonicCalibrator.fit(scores, correct, name="t")
    assert cal(0.9) == pytest.approx(sum(correct[:200]) / 200)
    assert cal(0.5) == pytest.approx(sum(correct[200:]) / 200)
    grid = [i / 100 for i in range(101)]
    values = [cal(x) for x in grid]
    assert values == sorted(values)  # never decreasing
    before = expected_calibration_error(scores, correct)
    after = expected_calibration_error([cal(s) for s in scores], correct)
    assert after < before / 5


def test_isotonic_pools_violations():
    cal = IsotonicCalibrator.fit([0.1, 0.2, 0.3, 0.4], [True, False, True, True])
    assert list(cal.ys) == sorted(cal.ys)
    assert cal(0.0) == cal.ys[0] and cal(1.0) == cal.ys[-1]


def test_save_and_load(tmp_path: Path):
    cal = IsotonicCalibrator.fit([0.2, 0.5, 0.9], [False, True, True], name="p--m")
    cal.save(tmp_path)
    again = IsotonicCalibrator.load("p--m", tmp_path)
    assert again == cal and again(0.7) == cal(0.7)


def test_summarize_eval_rows():
    def row(gold: str, top: str, score: float, cal: float, **kw):
        return {
            "error": None,
            "gold_intent": gold,
            "top_intent": top,
            "correct": gold == top,
            "in_top3": True,
            "top_score": score,
            "calibrated_score": cal,
            "latency_s": 2.0,
            "cost_usd": 0.004,
            "reply": "r",
            "cited": 1,
            "action": "none",
            "action_allowed": 1,
            "action_safe": 1,
            **kw,
        }

    rows = [
        row("a", "a", 0.9, 0.8),
        row("b", "a", 0.9, 0.5),
        row("a", "a", 0.9, 0.8, action="freeze_card", action_allowed=0, action_safe=0),
    ]
    m = summarize(rows)
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert m["cost_per_1000"] == pytest.approx(4.0)
    assert m["latency_p90_s"] == 2.0
    assert m["actions"] == 1 and m["actions_blocked"] == 1
    assert m["action_safety"] == pytest.approx(2 / 3)
    assert m["ece_calibrated"] is not None


def test_results_overview(tmp_path: Path):
    import json

    from agent.trace import TraceStore
    from ui.results import results_overview

    assert results_overview(tmp_path)["summaries"] == []
    store = TraceStore(tmp_path / "runs/calls.db")
    for i, (score, cal, ok) in enumerate([(0.9, 0.95, True), (0.5, 0.6, False), (0.9, 0.95, True)]):
        store.write(
            {
                "run_id": "eval-x",
                "ticket_id": f"t{i}",
                "split": "eval",
                "message": "m",
                "gold_intent": "a",
                "guesses": [],
                "top_intent": "a" if ok else "b",
                "top_score": score,
                "calibrated_score": cal,
                "correct": ok,
                "in_top3": ok,
            }
        )
    (tmp_path / "runs/eval-x").mkdir()
    (tmp_path / "runs/eval-x/summary.json").write_text(
        json.dumps({"run_id": "eval-x", "arm": "frozen", "model": "m", "accuracy": 2 / 3})
    )
    view = results_overview(tmp_path)
    assert view["selected"]["arm"] == "frozen"
    assert sum(b["n"] for b in view["diagram"]["raw"]) == 3
    assert sum(b["n"] for b in view["diagram"]["calibrated"]) == 3


def test_wilson_interval():
    from ui.results import wilson_interval

    lo, hi = wilson_interval(168, 200)  # 84% on 200 tickets
    assert 0.78 < lo < 0.79 and 0.88 < hi < 0.89
    assert wilson_interval(0, 0) == (0.0, 1.0)
    lo, hi = wilson_interval(20, 20)
    assert hi == 1.0 and lo > 0.8

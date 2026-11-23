"""Day 8 acceptance: weekly review counts respect the cap, and reviewed labels are saved."""

from __future__ import annotations

import random
from pathlib import Path

from sim.reviewer import LabelStore, ReviewPolicy, review_week, select

POLICY = ReviewPolicy(low_confidence=0.70, random_rate=0.20, weekly_cap=300, tickets_per_week=1000)


def week(n: int, unsure: int, seed: int = 0) -> list[dict]:
    """n tickets; the first `unsure` have calibrated confidence below 0.70."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        score = rng.uniform(0.1, 0.69) if i < unsure else rng.uniform(0.71, 0.99)
        gold = "card_arrival"
        top = gold if rng.random() < score else "card_delivery_estimate"
        rows.append(
            {
                "ticket_id": f"t{i:04d}",
                "top_intent": top,
                "gold_intent": gold,
                "top_score": score,
                "calibrated_score": score,
                "error": None,
            }
        )
    return rows


def test_cap_scales_with_week_size():
    assert POLICY.cap_for(1000) == 300
    assert POLICY.cap_for(100) == 30
    assert POLICY.cap_for(1) == 1


def test_all_unsure_plus_twenty_percent_random():
    chosen = select(week(1000, unsure=100), POLICY, random.Random(0))
    reasons = [c.reason for c in chosen]
    assert reasons.count("low_confidence") == 100
    assert reasons.count("random") == 180  # 20% of the other 900
    assert len(chosen) == 280 <= 300


def test_cap_is_never_exceeded_and_least_sure_come_first():
    rows = week(1000, unsure=450)
    chosen = select(rows, POLICY, random.Random(0))
    assert len(chosen) == 300 and all(c.reason == "low_confidence" for c in chosen)
    picked = [c.score for c in chosen]
    others = [
        r["calibrated_score"] for r in rows if r["ticket_id"] not in {c.ticket_id for c in chosen}
    ]
    assert max(picked) <= min(s for s in others if s < 0.70)


def test_random_fills_only_the_room_left():
    chosen = select(week(1000, unsure=290), POLICY, random.Random(0))
    assert len(chosen) == 300
    assert sum(c.reason == "random" for c in chosen) == 10


def test_selection_is_reproducible_for_a_seed():
    rows = week(500, unsure=40)
    a = select(rows, POLICY, random.Random("review-0-3"))
    b = select(rows, POLICY, random.Random("review-0-3"))
    assert a == b


def test_errors_are_never_reviewed():
    rows = week(50, unsure=50)
    for r in rows[:10]:
        r["error"] = "boom"
    chosen = select(rows, POLICY, random.Random(0))
    assert not {c.ticket_id for c in chosen} & {r["ticket_id"] for r in rows[:10]}


def test_review_week_saves_labels_with_the_true_intent(tmp_path: Path):
    store = LabelStore(tmp_path / "calls.db")
    weeks = {1: week(100, unsure=12, seed=1), 2: week(100, unsure=50, seed=2)}
    for n, rows in weeks.items():
        saved = review_week("run", n, rows, POLICY, seed=0, store=store)
        assert len(saved) <= POLICY.cap_for(100)
    for n in weeks:
        stats = store.week_stats("run", n)
        assert stats["reviewed"] <= 30
        assert stats["reviewed"] == stats["low_confidence"] + stats["random"]
    labels = store.labels("run")
    assert labels and all(lab["reviewer_intent"] == "card_arrival" for lab in labels)
    assert all(lab["corrected"] == (lab["agent_intent"] != "card_arrival") for lab in labels)
    assert {lab["week"] for lab in store.labels("run", up_to_week=1)} == {1}
    # re-running a week replaces, never duplicates
    review_week("run", 1, weeks[1], POLICY, seed=0, store=store)
    assert len(store.labels("run")) == len(labels)


def test_policy_from_config():
    cfg = {
        "review": {"low_confidence": 0.6, "random_rate": 0.1, "weekly_cap": 200},
        "stream": {"tickets_per_week": 1000},
    }
    p = ReviewPolicy.from_config(cfg)
    assert (p.low_confidence, p.random_rate, p.cap_for(100)) == (0.6, 0.1, 20)


def test_part_of_the_cap_is_kept_for_the_random_sample():
    import random as _random

    from sim.reviewer import ReviewPolicy as _P
    from sim.reviewer import select as _select

    traces = [
        {
            "ticket_id": f"t{i:03d}",
            "top_score": 0.1 if i < 80 else 0.95,
            "calibrated_score": None,
            "error": None,
        }
        for i in range(100)
    ]
    p = _P(
        low_confidence=0.7,
        random_rate=0.2,
        weekly_cap=300,
        tickets_per_week=1000,
        random_reserve=0.2,
    )
    chosen = _select(traces, p, _random.Random(0))
    reasons = [c.reason for c in chosen]
    assert len(chosen) == 30  # cap for 100 tickets
    assert reasons.count("low_confidence") == 24 and reasons.count("random") == 6
    no_reserve = _select(traces, _P(random_reserve=0.0), _random.Random(0))
    assert all(c.reason == "low_confidence" for c in no_reserve)  # the old behaviour

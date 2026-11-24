"""Day 20 acceptance: a deliberately weaker small model is refused by the deploy gate. No model:
system scores are built from hand-made answers."""

from __future__ import annotations

from pathlib import Path

from small_model.deploy_gate import (
    NONE,
    GateLog,
    GatePolicy,
    LivePointer,
    decide,
    score_system,
    write_card,
)

COSTS = {"classify_cost": 0.00013, "reply_cost": 0.00009}
POLICY = GatePolicy(per_intent_max_drop=0.10, min_tickets=10)

# 60 eval tickets: 20 each of three intents. Haiku gets 80% of each right.
GOLD = ["a"] * 20 + ["b"] * 20 + ["c"] * 20
HAIKU = [g if i % 5 else "x" for i, g in enumerate(GOLD)]


def system(name, small_right_on, take=None):
    """A small model that is right on intents in `small_right_on`, taking tickets `take`."""
    use = [True] * len(GOLD) if take is None else take
    small = [g if g in small_right_on else "wrong" for g in GOLD]
    return score_system(name, GOLD, HAIKU, use, small, **COSTS)


def test_a_deliberately_weaker_model_is_refused():
    current = system("good", {"a", "b", "c"})  # right on everything
    weaker = system("weaker", {"a", "b"})  # intent c collapses
    d = decide(weaker, current, POLICY)
    assert not d.accepted
    assert "less accurate" in d.reason and "intent(s) fell more than 10 points" in d.reason
    assert d.intent_drops[0]["intent"] == "c" and d.intent_drops[0]["drop"] == 1.0


def test_a_rare_intent_collapsing_is_caught_even_when_the_average_rises():
    gold = ["a"] * 20 + ["b"] * 20 + ["c"] * 20 + ["d"] * 20
    haiku = [g if i % 5 else "x" for i, g in enumerate(gold)]  # 80% on every intent
    current = score_system(NONE, gold, haiku, None, None, **COSTS)
    # perfect on a, b and d; intent c collapses to 25%: the average still rises to 81.25%
    small = [g if (g != "c" or i % 4 == 0) else "wrong" for i, g in enumerate(gold)]
    cand = score_system("cand", gold, haiku, [True] * len(gold), small, **COSTS)
    assert cand.accuracy > current.accuracy  # the average alone would let it through
    d = decide(cand, current, POLICY)
    assert not d.accepted and "c 80% -> 25%" in d.reason


def test_more_expensive_or_too_few_tickets():
    cheap = system("cheap", {"a", "b", "c"})
    pricey = system("pricey", {"a", "b", "c"}, take=[False] * len(GOLD))  # Haiku everywhere
    assert "more expensive" in decide(pricey, cheap, POLICY).reason
    small_policy = GatePolicy(per_intent_max_drop=0.10, min_tickets=30)  # nothing judged
    assert decide(system("w", {"a", "b"}), cheap, small_policy).intent_drops == []


def test_a_better_and_cheaper_model_is_accepted_over_haiku_alone():
    haiku_only = score_system(NONE, GOLD, HAIKU, None, None, **COSTS)
    better = system("better", {"a", "b", "c"})
    d = decide(better, haiku_only, POLICY)
    assert d.accepted and better.cost_per_1000 < haiku_only.cost_per_1000
    assert better.coverage == 1.0 and haiku_only.coverage == 0.0


def test_decisions_and_cards_reach_the_dashboard(tmp_path: Path):
    import json
    import sqlite3

    from small_model.dataset import TrainSetStore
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
    card = tmp_path / "runs" / "r" / "small_models" / "cards" / "weaker.json"
    write_card(card, {"model": "weaker"})
    d = decide(system("weaker", {"a"}), system("good", {"a", "b", "c"}), POLICY)
    GateLog(db).save("r", 8, d, str(card.relative_to(tmp_path)))
    dep = train_sets_overview(tmp_path, "r")["deploy"]
    assert dep["live"] == NONE and dep["decisions"][0]["card"] == {"model": "weaker"}
    assert dep["decisions"][0]["accepted"] is False


def test_live_pointer_log_and_cards(tmp_path: Path):
    live = LivePointer(tmp_path / "small_models")
    assert live.get() == NONE
    live.set("combined-week1", "gate accepted")
    assert live.get() == "combined-week1"
    assert live.history()[-1]["from"] == NONE and live.history()[-1]["to"] == "combined-week1"
    log = GateLog(tmp_path / "calls.db")
    d = decide(system("weaker", {"a"}), system("good", {"a", "b", "c"}), POLICY)
    log.save("r", 3, d, "card.json")
    (row,) = log.rows("r")
    assert (
        row["accepted"] is False and row["week"] == 3 and row["decision"]["candidate"] == "weaker"
    )
    write_card(tmp_path / "card.json", {"x": 1})
    try:
        write_card(tmp_path / "card.json", {"x": 2})
        raise AssertionError("overwrote a card")
    except FileExistsError:
        pass


V2 = GatePolicy(per_intent_max_drop=0.10, min_tickets=10, significance=0.05, name="v2-sample-aware")


def test_v2_still_refuses_the_weaker_model_and_a_collapse():
    current = system("good", {"a", "b", "c"})
    d = decide(system("weaker", {"a", "b"}), current, V2)
    assert not d.accepted and "fell clearly" in d.reason and d.policy == "v2-sample-aware"
    assert d.intent_drops[0]["lost"] == 20 and d.intent_drops[0]["p"] < 1e-5

    gold = ["a"] * 20 + ["b"] * 20 + ["c"] * 20 + ["d"] * 20
    haiku = [g if i % 5 else "x" for i, g in enumerate(gold)]
    cur = score_system(NONE, gold, haiku, None, None, **COSTS)
    small = [g if (g != "c" or i % 4 == 0) else "wrong" for i, g in enumerate(gold)]
    cand = score_system("cand", gold, haiku, [True] * len(gold), small, **COSTS)
    assert not decide(cand, cur, V2).accepted  # c: 80% -> 25%, 12 lost vs 1 gained


def test_v2_ignores_a_two_ticket_wobble_that_v1_refuses():
    gold = ["a"] * 12 + ["b"] * 12
    cur_ans = list(gold)
    cand_ans = list(gold)
    cand_ans[0] = cand_ans[1] = "wrong"  # a: 100% -> 83%, two tickets
    cand_ans[12] = "a"  # b loses one too...
    cur_ans[13] = "x"  # ...but gains one elsewhere in b
    cur = score_system("cur", gold, cur_ans, None, None, **COSTS)
    cand = score_system("cand", gold, cur_ans, [True] * 24, cand_ans, **COSTS)
    cand.accuracy = cur.accuracy  # isolate the per-intent rule
    assert not decide(cand, cur, POLICY).accepted  # v1: a fell 17 points
    d = decide(cand, cur, V2)
    assert d.accepted, d.reason  # v2: 2 lost, 0 gained is p = 0.25, not clear
    assert d.intent_drops[0]["lost"] == 2 and d.intent_drops[0]["p"] == 0.25


def test_an_identical_model_is_never_refused_by_v2():
    s = system("same", {"a", "b"})
    assert decide(s, system("same-again", {"a", "b"}), V2).accepted

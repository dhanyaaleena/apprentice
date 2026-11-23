"""Day 14 acceptance: a deliberately bad rule is rejected by the gate. No model: the predictor
is a fake whose answers depend on the memory, the way a real rule changes the agent."""

from __future__ import annotations

from pathlib import Path

from memory.gate import GatePolicy, evaluate, gate, gate_log, regression_set
from memory.store import Memory, MemoryStore

POLICY = GatePolicy(regression_max=300, keep_rate=0.98, canary_max_drop=0.01)

# 40 reviewed stream tickets and 20 canary tickets, half card_arrival, half card_delivery_estimate.
LABELS = [
    {
        "ticket_id": f"s{i}",
        "reviewer_intent": "card_arrival" if i % 2 else "card_delivery_estimate",
        "agent_intent": "x",
        "corrected": 0,
        "week": 1 + i % 3,
    }
    for i in range(40)
]
CANARY = {f"c{i}": "card_arrival" if i % 2 else "card_delivery_estimate" for i in range(20)}
TRUTH = {**{lab["ticket_id"]: lab["reviewer_intent"] for lab in LABELS}, **CANARY}

GOOD_RULE = {"id": "good", "text": "fine", "intents": ["a", "b"]}
BAD_RULE = {
    "id": "bad",
    "text": "Anything about a card -> card_arrival.",
    "intents": ["card_arrival", "card_delivery_estimate"],
}


def fake_predict(memory: Memory, ids: list[str]) -> dict[str, str]:
    """Right on everything, unless memory carries the bad rule, which drags every delivery
    question into card_arrival: the over-correction PLAN.md warns about."""
    bad = any(r["id"] == "bad" for r in memory.rules)
    return {t: "card_arrival" if bad else TRUTH[t] for t in ids}


def test_a_deliberately_bad_rule_is_rejected_and_logged(tmp_path: Path):
    store = MemoryStore(tmp_path / "memory")
    store.live()  # v0, empty
    bad = store.create(rules=[BAD_RULE], parent=0, note="bad rule")

    result = gate(
        store, bad.version, labels=LABELS, canary=CANARY, predict=fake_predict, policy=POLICY
    )
    assert not result.accepted
    assert result.regression_kept == 0.5 and result.canary_candidate == 0.5
    assert "kept 50.0%" in result.reason and "canary accuracy fell 50.0 points" in result.reason
    assert all(b["candidate_said"] == "card_arrival" for b in result.broken)
    assert store.live_version() == 0  # the pointer did not move
    log = gate_log(store.dir)
    assert len(log) == 1 and log[0]["accepted"] is False and log[0]["candidate"] == bad.version


def test_a_harmless_version_is_accepted_and_goes_live(tmp_path: Path):
    store = MemoryStore(tmp_path / "memory")
    store.live()
    good = store.create(rules=[GOOD_RULE], parent=0, note="good")
    result = gate(
        store, good.version, labels=LABELS, canary=CANARY, predict=fake_predict, policy=POLICY
    )
    assert result.accepted and result.regression_kept == 1.0
    assert store.live_version() == good.version
    assert store.pointer_log()[-1]["reason"].startswith("gate accepted")


def test_thresholds_are_exact():
    """98% kept passes and 97% fails; a canary drop above 1 point fails."""
    labels = [
        {
            "ticket_id": f"r{i}",
            "reviewer_intent": "card_arrival",
            "agent_intent": "x",
            "corrected": 0,
            "week": 1,
        }
        for i in range(100)
    ]
    truth = {**{lab["ticket_id"]: "card_arrival" for lab in labels}, **CANARY}
    reg_ids, can_ids = sorted(f"r{i}" for i in range(100)), sorted(CANARY)

    def predict_with(n_wrong_reg: int, n_wrong_canary: int):
        wrong = set(reg_ids[:n_wrong_reg]) | set(can_ids[:n_wrong_canary])

        def p(memory: Memory, ids: list[str]) -> dict[str, str]:
            if memory.version == 0:  # the current version is right on everything
                return {t: truth[t] for t in ids}
            return {t: "wrong" if t in wrong else truth[t] for t in ids}

        return p

    cur, cand = Memory(0, None), Memory(1, 0)

    def run(n_reg: int, n_can: int):
        return evaluate(
            cand,
            cur,
            labels=labels,
            canary=CANARY,
            predict=predict_with(n_reg, n_can),
            policy=POLICY,
        )

    assert run(2, 0).regression_kept == 0.98 and run(2, 0).accepted  # exactly 98% passes
    assert not run(3, 0).accepted  # 97% fails
    dropped = run(0, 1)  # one of 20 canary tickets: a 5-point drop
    assert not dropped.accepted and "canary" in dropped.reason


def test_regression_set_only_uses_tickets_the_current_version_gets_right():
    preds = {"s1": "card_arrival", "s2": "wrong", "s3": "card_arrival"}
    labels = [
        {"ticket_id": t, "reviewer_intent": "card_arrival", "week": w}
        for t, w in (("s1", 1), ("s2", 2), ("s3", 3))
    ]
    assert regression_set(labels, preds, limit=10) == ["s3", "s1"]  # newest week first
    assert regression_set(labels, preds, limit=1) == ["s3"]


def test_policy_from_config():
    p = GatePolicy.from_config(
        {"gate_regression_max": 50, "gate_keep_rate": 0.9, "gate_canary_max_drop": 0.02}
    )
    assert (p.regression_max, p.keep_rate, p.canary_max_drop) == (50, 0.9, 0.02)

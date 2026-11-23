"""Arm B's learning step with fakes (no model): corrections become a candidate memory, the gate
decides, and a candidate whose new rules fail is retried without them."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from memory.gate import GatePolicy, gate_log
from memory.store import Memory, MemoryStore
from sim.arms import FastLoopArm

CANARY = {f"c{i}": "card_arrival" for i in range(10)}
TRUTH = {**CANARY, **{f"t{i}": "card_arrival" for i in range(10)}}


def lab(tid: str, right: str, agent: str, week: int = 1) -> dict:
    return {
        "ticket_id": tid,
        "reviewer_intent": right,
        "agent_intent": agent,
        "corrected": int(right != agent),
        "reason": "random",
        "week": week,
    }


class FakeWriter:
    def write(self, mixup, messages, week):
        a, b = mixup["intents"]
        return {
            "id": f"{a}__vs__{b}",
            "text": "bad",
            "intents": [a, b],
            "count": mixup["count"],
            "week": week,
        }


def predict(memory: Memory, ids: list[str]) -> dict[str, str]:
    """Any rule ruins everything; examples alone are harmless."""
    return {t: "wrong" if memory.rules else TRUTH.get(t, "card_arrival") for t in ids}


def arm(tmp_path: Path) -> FastLoopArm:
    a = object.__new__(FastLoopArm)
    a.run_id, a.chunk, a.min_confusions, a.max_rules, a.k = "r", 100, 3, 40, 5
    a.policy = GatePolicy(regression_max=300, keep_rate=0.98, canary_max_drop=0.01)
    a.store = MemoryStore(tmp_path / "memory")
    a.predict, a.writer, a.canary = predict, FakeWriter(), CANARY
    a.messages = {f"t{i}": f"message {i}" for i in range(10)}
    a.labels_seen, a._indexes = [], {}
    return a


def week_labels() -> list[dict]:
    wrong = [lab(f"t{i}", "card_arrival", "card_delivery_estimate") for i in range(3)]
    return wrong + [lab(f"t{i}", "card_arrival", "card_arrival") for i in range(3, 10)]


def traces(run_id: str, week: int):
    return [{"ticket_id": f"t{i}", "top_intent": "card_arrival"} for i in range(10)]


def test_bad_rules_are_rejected_and_examples_still_go_live(tmp_path: Path):
    a = arm(tmp_path)
    a.after_week(
        SimpleNamespace(number=1), None, SimpleNamespace(week_rows=traces), "r", week_labels()
    )
    log = gate_log(a.store.dir)
    assert [g["kind"] for g in log] == ["with new rules", "retry without new rules"]
    assert log[0]["accepted"] is False and log[0]["week"] == 1
    assert log[1]["accepted"] is True
    live = a.store.live()
    assert live.version == log[1]["candidate"] and not live.rules
    assert sorted(e["ticket_id"] for e in live.examples) == ["t0", "t1", "t2"]


def test_nothing_new_means_no_candidate(tmp_path: Path):
    a = arm(tmp_path)
    approved = [lab(f"t{i}", "card_arrival", "card_arrival") for i in range(5)]
    a.after_week(SimpleNamespace(number=1), None, SimpleNamespace(week_rows=traces), "r", approved)
    assert gate_log(a.store.dir) == [] and a.store.live().version == 0


def test_rules_are_only_pruned_after_a_full_week(tmp_path: Path):
    a = arm(tmp_path)
    young = {"id": "x__vs__y", "text": "r", "intents": ["x", "y"], "week": 2}
    old = {"id": "p__vs__q", "text": "r", "intents": ["p", "q"], "week": 1}
    a.store.live()
    mem = a.store.create(rules=[young, old], parent=0)
    rows = [{"ticket_id": "t1", "top_intent": "card_arrival", "week": 2}]
    kept, dropped = a._prune(mem, rows, week=2)
    assert [r["id"] for r in kept] == ["x__vs__y"]  # written this week: not judged yet
    assert [r["id"] for r in dropped] == ["p__vs__q"]  # a full week, never fired


def test_resuming_skips_weeks_already_learned(tmp_path: Path):
    a = arm(tmp_path)
    a.store.live()
    (a.store.dir / "gate_log.jsonl").write_text('{"week": 3, "accepted": true, "candidate": 1}\n')
    a.after_week(
        SimpleNamespace(number=2), None, SimpleNamespace(week_rows=traces), "r", week_labels()
    )
    assert len(gate_log(a.store.dir)) == 1 and a.labels_seen == []  # nothing replayed

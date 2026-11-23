"""Day 11 acceptance: rollback restores the previous memory version exactly."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from memory.store import CorruptMemory, MemoryStore

EX1 = {
    "ticket_id": "train-00001",
    "message": "where is my card",
    "intent": "card_arrival",
    "wrong_guess": "card_delivery_estimate",
    "week": 1,
}
EX2 = {
    "ticket_id": "train-00002",
    "message": "how long for delivery",
    "intent": "card_delivery_estimate",
    "wrong_guess": "card_arrival",
    "week": 1,
}
RULE = {
    "id": "r1",
    "text": "Ordered but not arrived -> card_arrival; general timing -> card_delivery_estimate.",
    "intents": ["card_arrival", "card_delivery_estimate"],
    "from_tickets": ["train-00001", "train-00002"],
    "week": 1,
}


def test_first_use_gives_an_empty_live_v0(tmp_path: Path):
    store = MemoryStore(tmp_path / "memory")
    mem = store.live()
    assert (mem.version, mem.examples, mem.rules) == (0, (), ())
    assert store.live_version() == 0 and store.versions() == [0]


def test_rollback_restores_the_previous_version_exactly(tmp_path: Path):
    store = MemoryStore(tmp_path / "memory")
    v0 = store.live()
    v1 = store.create(examples=[EX1], parent=0, note="week 1 corrections")
    store.set_live(1, reason="gate accepted")
    v1_bytes = (tmp_path / "memory/v1.json").read_bytes()

    v2 = store.create(examples=[EX1, EX2], rules=[RULE], parent=1, note="bad rule")
    store.set_live(2, reason="gate accepted")
    assert store.live() == v2 and store.live().rules == (RULE,)

    restored = store.rollback(1, reason="rule hurt accuracy")
    assert restored == v1  # same version, parent, examples, rules and note
    assert store.live() == v1 and store.live().hash == v1.hash
    assert (tmp_path / "memory/v1.json").read_bytes() == v1_bytes  # file untouched
    assert store.versions() == [0, 1, 2]  # nothing deleted; v2 can come back
    assert store.rollback(0) == v0
    assert [e["to"] for e in store.pointer_log()] == [0, 1, 2, 1, 0]
    assert store.pointer_log()[3]["reason"] == "rule hurt accuracy"


def test_versions_are_never_overwritten(tmp_path: Path):
    store = MemoryStore(tmp_path / "memory")
    store.create(note="a")
    store.create(note="b")
    assert [store.load(v).note for v in store.versions()] == ["a", "b"]
    path = tmp_path / "memory/v0.json"
    assert not os.stat(path).st_mode & stat.S_IWUSR  # read-only on disk
    with pytest.raises(FileExistsError):
        path.open("x")


def test_tampering_is_detected(tmp_path: Path):
    store = MemoryStore(tmp_path / "memory")
    store.create(examples=[EX1], note="v0")
    path = tmp_path / "memory/v0.json"
    record = json.loads(path.read_text())
    record["examples"][0]["intent"] = "lost_or_stolen_card"
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    path.write_text(json.dumps(record))
    with pytest.raises(CorruptMemory):
        store.load(0)
    with pytest.raises(CorruptMemory):
        store.set_live(0, reason="should refuse")


def test_rollback_to_a_missing_version_fails_and_keeps_the_pointer(tmp_path: Path):
    store = MemoryStore(tmp_path / "memory")
    store.live()
    with pytest.raises(KeyError):
        store.rollback(7)
    assert store.live_version() == 0


def test_for_run_keeps_arms_apart(tmp_path: Path):
    a = MemoryStore.for_run("sim-fast-s0", tmp_path)
    b = MemoryStore.for_run("sim-fast-s1", tmp_path)
    a.create(examples=[EX1])
    assert a.versions() == [0] and b.versions() == []


def test_memory_view_shows_versions_changes_and_pointer(tmp_path: Path):
    from ui.memory_view import memory_overview

    assert memory_overview(tmp_path) == {"runs": [], "run": None}
    store = MemoryStore.for_run("sim-fast-s0", tmp_path / "runs")
    store.live()
    store.create(examples=[EX1], parent=0, note="week 1")
    store.set_live(1, reason="gate accepted")
    store.create(examples=[EX1, EX2], rules=[RULE], parent=1, note="week 2")
    store.set_live(2, reason="gate accepted")
    store.rollback(1, reason="manual rollback")

    view = memory_overview(tmp_path)
    assert view["run"] == "sim-fast-s0" and view["live"] == 1
    assert [v["version"] for v in view["versions"]] == [0, 1, 2]
    assert view["detail"]["version"] == 1  # the live one by default
    two = memory_overview(tmp_path, "sim-fast-s0", 2)["detail"]
    assert [e["new"] for e in two["examples"]] == [False, True]
    assert two["rules"][0]["new"] is True and not two["live"]
    assert view["pointer_log"][-1]["reason"] == "manual rollback"

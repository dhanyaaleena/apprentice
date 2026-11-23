from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from review.practice import PRACTICE_RUN, add_practice_items, intent_catalog
from review.store import ReviewStore
from sim.banking77 import RAW_DIR, Ticket
from sim.splits import build_splits
from ui import review_api

CFG = {
    "stream": {
        "shuffle_seed": 42,
        "weeks": 4,
        "tickets_per_week": 40,
        "dev_size": 40,
        "drift_intents": 2,
        "drift_intents_week": 3,
        "policy_v2_week": 4,
    },
    "eval": {"weekly_sample": 20, "canary_size": 10},
}


@pytest.fixture(autouse=True)
def small_dataset(monkeypatch):
    monkeypatch.setattr("sim.banking77.EXPECTED_ROWS", {"train": 200, "test": 50})


@pytest.fixture
def project(tmp_path: Path) -> Path:
    train = [Ticket(f"train-{i:05d}", f"card msg {i}", f"intent_{i % 8}") for i in range(200)]
    test = [Ticket(f"test-{i:05d}", f"q {i}", f"intent_{i % 8}") for i in range(50)]
    (tmp_path / "data/splits").mkdir(parents=True)
    (tmp_path / "data/splits/splits.json").write_text(json.dumps(build_splits(train, test, CFG)))
    raw = tmp_path / RAW_DIR
    raw.mkdir(parents=True)
    for name, rows in (("train.csv", train), ("test.csv", test)):
        with (raw / name).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["text", "category"])
            w.writerows([t.text, t.intent] for t in rows)
    return tmp_path


def agent_item(store: ReviewStore, ticket: str = "train-00001", gold: str = "card_arrival") -> int:
    return store.enqueue(
        run_id="r1",
        ticket_id=ticket,
        message="where is my card",
        gold_intent=gold,
        source="agent",
        selected_reason="low_confidence",
        agent_intent="card_delivery_estimate",
        agent_confidence=0.41,
        agent_top3=[
            {"intent": "card_delivery_estimate", "score": 0.41},
            {"intent": "card_arrival", "score": 0.38},
            {"intent": "lost_or_stolen_card", "score": 0.1},
        ],
        agent_reply="Cards arrive in 3-5 days.",
        agent_action="none",
    )


def test_dataset_label_is_hidden_until_decided(tmp_path: Path):
    store = ReviewStore(tmp_path / "db.sqlite")
    item_id = agent_item(store)
    pending = store.next_pending()
    assert pending["id"] == item_id and "gold_intent" not in pending
    assert pending["agent_top3"][0]["intent"] == "card_delivery_estimate"
    decided = store.submit(item_id, reviewer_intent="card_arrival", reply_ok=False, note="wrong")
    assert decided["gold_intent"] == "card_arrival"
    assert decided["verdict"] == "corrected" and decided["agrees_with_dataset"]
    assert decided["agent_was_right"] is False and decided["reply_ok"] == 0
    assert store.next_pending() is None


def test_approving_the_agent(tmp_path: Path):
    store = ReviewStore(tmp_path / "db.sqlite")
    item_id = agent_item(store, gold="card_delivery_estimate")
    d = store.submit(item_id, reviewer_intent="card_delivery_estimate")
    assert d["verdict"] == "approved" and d["agent_was_right"]


def test_answers_can_be_changed_and_duplicates_are_ignored(tmp_path: Path):
    store = ReviewStore(tmp_path / "db.sqlite")
    item_id = agent_item(store)
    assert agent_item(store) is None  # same run + ticket
    first = store.submit(item_id, reviewer_intent="card_delivery_estimate", reply_ok=True)
    assert first["verdict"] == "approved"
    changed = store.submit(item_id, reviewer_intent="card_arrival", reply_ok=False, note="oops")
    assert changed["verdict"] == "corrected" and changed["reply_ok"] == 0
    assert changed["note"] == "oops" and store.stats()["reviewed"] == 1  # replaced, not added
    assert store.item(item_id)["reviewer_intent"] == "card_arrival"
    with pytest.raises(KeyError):
        store.submit(999, reviewer_intent="card_arrival")


def test_pending_item_hides_the_label_and_decided_shows_it(tmp_path: Path):
    store = ReviewStore(tmp_path / "db.sqlite")
    item_id = agent_item(store)
    assert "gold_intent" not in store.item(item_id)
    store.submit(item_id, reviewer_intent="card_arrival")
    assert store.item(item_id)["gold_intent"] == "card_arrival"
    assert store.item(999) is None


def test_policy_backfill(tmp_path: Path):
    store = ReviewStore(tmp_path / "db.sqlite")
    item_id = agent_item(store)
    assert store.item(item_id)["policy_section"] is None
    assert store.backfill_policy({("r1", "train-00001"): ("P1.5", "v2")}) == 1
    got = store.item(item_id)
    assert (got["policy_section"], got["policy_version"]) == ("P1.5", "v2")
    assert store.backfill_policy({("r1", "train-00001"): ("P1.5", "v2")}) == 0


def test_skip_and_stats(tmp_path: Path):
    store = ReviewStore(tmp_path / "db.sqlite")
    a = agent_item(store, "train-00001", gold="card_arrival")
    b = agent_item(store, "train-00002", gold="card_arrival")
    c = agent_item(store, "train-00003", gold="card_arrival")
    store.skip(a)
    store.submit(b, reviewer_intent="card_arrival")
    store.submit(c, reviewer_intent="lost_or_stolen_card")
    s = store.stats()
    assert (s["pending"], s["reviewed"], s["skipped"], s["agree"]) == (0, 2, 1, 1)
    assert s["agreement_rate"] == 0.5
    assert s["top_disagreements"] == [
        {"reviewer_intent": "lost_or_stolen_card", "gold_intent": "card_arrival", "n": 1}
    ]
    assert [h["id"] for h in store.history()] == [c, b]


def test_practice_items_come_from_dev_and_never_repeat(project: Path):
    splits = json.loads((project / "data/splits/splits.json").read_text())
    from sim.banking77 import load_all

    tickets = load_all(project / RAW_DIR)
    store = ReviewStore(project / "runs/calls.db")
    assert add_practice_items(store, splits, tickets, 15) == 15
    assert add_practice_items(store, splits, tickets, 50) == 25  # only 40 dev tickets exist
    queued = store.queued_ticket_ids(PRACTICE_RUN)
    assert queued == set(splits["dev"])
    item = store.next_pending()
    assert item["source"] == "practice" and item["agent_intent"] is None
    assert store.submit(item["id"], reviewer_intent="intent_1")["verdict"] == "labelled"
    catalog = intent_catalog(splits, tickets)
    assert len(catalog) == 8 and all(c["examples"] for c in catalog)


def test_api_validates_input(project: Path):
    status, body = review_api.post_practice(project, {"n": 3})
    assert status == 200 and body["added"] == 3
    assert review_api.post_practice(project, {"n": 0})[0] == 400
    assert review_api.post_practice(project, {"n": "lots"})[0] == 400

    status, state = review_api.get_state(project)
    item_id = state["next"]["id"]
    assert review_api.post_submit(project, item_id, {"reviewer_intent": "not_an_intent"})[0] == 400
    assert (
        review_api.post_submit(project, item_id, {"reviewer_intent": "intent_1", "reply_ok": 5})[0]
        == 400
    )
    assert review_api.post_submit(project, 999, {"reviewer_intent": "intent_1"})[0] == 404
    status, body = review_api.post_submit(project, item_id, {"reviewer_intent": "intent_1"})
    assert status == 200 and "gold_intent" in body["decided"]
    changed = review_api.post_submit(project, item_id, {"reviewer_intent": "intent_2"})
    assert changed[0] == 200 and changed[1]["decided"]["reviewer_intent"] == "intent_2"
    assert review_api.get_item(project, item_id)[1]["item"]["reviewer_intent"] == "intent_2"
    assert review_api.get_item(project, 999)[0] == 404
    assert review_api.get_intents(project)[1]["intents"][0]["intent"] == "intent_0"

"""Example retrieval with a fake embedder (no model download, no API calls)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from agent.classify_llm import user_message
from memory.embed import Embedder
from memory.examples import ExampleIndex, corrections_from_labels

VOCAB = ["card", "arrived", "delivery", "how", "long", "pin", "blocked", "refund", "money"]


class BagOfWords:
    """Deterministic fake encoder: word counts over a tiny vocabulary."""

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts, batch_size=64, normalize_embeddings=True):
        self.calls += 1
        rows = [[t.lower().count(w) for w in VOCAB] for t in texts]
        return np.asarray(rows, dtype=np.float32) + 1e-3


def ex(tid: str, msg: str, intent: str, wrong: str = "x") -> dict:
    return {"ticket_id": tid, "message": msg, "intent": intent, "wrong_guess": wrong, "week": 1}


def test_top_k_finds_the_most_similar_and_never_the_ticket_itself(tmp_path: Path):
    emb = Embedder(cache=tmp_path / "e.db", encoder=BagOfWords())
    pool = [
        ex("a", "my card has not arrived", "card_arrival"),
        ex("b", "how long does delivery take", "card_delivery_estimate"),
        ex("c", "my pin is blocked", "pin_blocked"),
        ex("d", "where is my refund money", "Refund_not_showing_up"),
    ]
    index = ExampleIndex(pool, emb)
    top = index.top("card not arrived yet", k=2)
    assert [t["ticket_id"] for t in top] == ["a", "b"] or top[0]["ticket_id"] == "a"
    assert top[0]["similarity"] >= top[1]["similarity"]
    assert all(
        t["ticket_id"] != "a" for t in index.top("my card has not arrived", k=3, exclude_ticket="a")
    )
    assert ExampleIndex([], emb).top("anything") == []


def test_embeddings_are_cached_on_disk(tmp_path: Path):
    enc = BagOfWords()
    emb = Embedder(cache=tmp_path / "e.db", encoder=enc)
    first = emb.encode(["card arrived", "pin blocked"])
    calls = enc.calls
    again = Embedder(cache=tmp_path / "e.db", encoder=enc).encode(["pin blocked", "card arrived"])
    assert enc.calls == calls  # served from the cache
    assert np.allclose(again[0], first[1]) and np.allclose(np.linalg.norm(again, axis=1), 1)


def test_corrections_only_where_the_agent_was_wrong():
    labels = [
        {"ticket_id": "t1", "reviewer_intent": "a", "agent_intent": "b", "corrected": 1, "week": 1},
        {"ticket_id": "t2", "reviewer_intent": "a", "agent_intent": "a", "corrected": 0, "week": 1},
    ]
    out = corrections_from_labels(labels, {"t1": "m1", "t2": "m2"})
    assert out == [
        {"ticket_id": "t1", "message": "m1", "intent": "a", "wrong_guess": "b", "week": 1}
    ]


def test_prompt_without_examples_is_unchanged_and_with_them_lists_corrections():
    assert user_message("hi") == "Customer message:\nhi"  # Day 4 cache stays valid
    msg = user_message(
        "where is my card", [ex("a", "card not here", "card_arrival", "card_delivery_estimate")]
    )
    assert '"card not here" -> card_arrival (not card_delivery_estimate)' in msg
    assert msg.endswith("Customer message:\nwhere is my card")

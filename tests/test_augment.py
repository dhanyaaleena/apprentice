"""Synthetic rewrites: only reviewer-labelled train rows are sources; duplicates and held-out
copies are dropped; calls go through the client with the augmenter role (fake SDK)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from llm.client import LLMClient, ResponseCache
from llm.config import ModelPrice, ModelsConfig
from small_model.augment import Rewriter, clean, sources


def row(tid, source, split, label="card_arrival", text=None):
    return {
        "ticket_id": tid,
        "text": text or f"message {tid}",
        "label": label,
        "source": source,
        "week": 3,
        "confidence": None,
        "split": split,
    }


def test_only_reviewer_train_rows_are_sources():
    rows = [
        row("a", "reviewer", "train"),
        row("b", "reviewer", "calib"),
        row("c", "model", "train"),
    ]
    assert [r["ticket_id"] for r in sources(rows)] == ["a"]


def test_clean_drops_copies_duplicates_and_held_out():
    src = row("a", "reviewer", "train", text="Where is my card?")
    seen: set[str] = set()
    out = clean(
        src,
        [
            "where is my  CARD?",
            "Card still not here",
            "card still not here",
            "When will it arrive",
            "",
        ],
        held_out={"when will it arrive"},
        seen=seen,
    )
    assert [r["text"] for r in out] == ["Card still not here"]
    assert out[0]["ticket_id"] == "a-r2" and out[0]["label"] == "card_arrival"
    assert out[0]["source"] == "rewrite" and out[0]["split"] == "train"


class FakeSDK:
    def __init__(self):
        self.requests: list[dict[str, Any]] = []
        self.messages = SimpleNamespace(create=self.create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **params):
        self.requests.append(params)
        ids = [json.loads(line)["id"] for line in params["messages"][0]["content"].splitlines()]
        items = [{"id": i, "rewrites": [f"{i} one", f"{i} two", f"{i} three"]} for i in ids]
        data = {
            "model": params["model"],
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": json.dumps({"items": items})}],
            "usage": {"input_tokens": 500, "output_tokens": 600},
        }
        return SimpleNamespace(to_dict=lambda: data)


def test_rewriter_batches_through_the_augmenter_role(tmp_path: Path):
    config = ModelsConfig(
        roles={"augmenter": "h", "judge": "h"},
        models={"h": ModelPrice(0.1, 0.5, 0.125, 0.01)},
        cache_dir=tmp_path / "cache",
    )
    sdk = FakeSDK()
    client = LLMClient(config, sdk=sdk, cache=ResponseCache(config.cache_dir))
    srcs = [row(f"t{i}", "reviewer", "train") for i in range(25)]
    got, stopped = Rewriter(client, n=3, batch=10, workers=2).run(srcs)
    assert not stopped and len(got) == 25 and got["t0"] == ["t0 one", "t0 two", "t0 three"]
    assert len(sdk.requests) == 3 and all(r["model"] == "h" for r in sdk.requests)
    schema = sdk.requests[0]["output_config"]["format"]["schema"]
    rewrites = schema["properties"]["items"]["items"]["properties"]["rewrites"]
    assert "minItems" not in rewrites  # the API rejects minItems > 1
    assert Rewriter(client, n=2).run(srcs[:1])[0]["t0"] == ["t0 one", "t0 two"]  # trimmed

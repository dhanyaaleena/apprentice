"""Classifier and trace store, with a fake SDK: no API calls."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent.catalog import IntentInfo, build_catalog
from agent.classify_llm import Guess, IntentClassifier, normalize
from agent.trace import TraceStore
from llm.client import CostLedger, LLMClient, ResponseCache
from llm.config import ModelPrice, ModelsConfig
from llm.store import CallStore
from policy.store import Policies
from sim.banking77 import Ticket
from ui.agent_view import agent_overview, trace_detail, trace_page

REPO = Path(__file__).resolve().parents[1]
CATALOG = [
    IntentInfo("card_arrival", "If your card hasn't arrived", ("where is my card",)),
    IntentInfo("card_delivery_estimate", "How long delivery takes", ("how long for a card",)),
    IntentInfo("lost_or_stolen_card", "Lost or stolen cards", ("I lost my card",)),
]


class FakeSDK:
    def __init__(self, answer: dict[str, Any]):
        self.answer = answer
        self.requests: list[dict[str, Any]] = []
        self.messages = SimpleNamespace(create=self.create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **params: Any) -> Any:
        self.requests.append(params)
        data = {
            "model": params["model"],
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": json.dumps(self.answer)}],
            "usage": {"input_tokens": 30, "output_tokens": 70, "cache_read_input_tokens": 8000},
        }
        return SimpleNamespace(to_dict=lambda: data)


def make_client(tmp_path: Path, answer: dict[str, Any]) -> LLMClient:
    config = ModelsConfig(
        roles={"agent": "m", "judge": "j"},
        models={
            "m": ModelPrice(input=2.0, output=10.0, cache_write=2.5, cache_read=0.1),
            "j": ModelPrice(input=4.0, output=20.0, cache_write=5.0, cache_read=0.2),
        },
        cache_dir=tmp_path / "cache",
    )
    ledger = CostLedger(store=CallStore(tmp_path / "calls.db"), run_id="t")
    return LLMClient(
        config, sdk=FakeSDK(answer), cache=ResponseCache(config.cache_dir), ledger=ledger
    )


ANSWER = {
    "first": {"intent": "card_arrival", "confidence": 0.7},
    "second": {"intent": "card_delivery_estimate", "confidence": 0.25},
    "third": {"intent": "lost_or_stolen_card", "confidence": 0.05},
}


def test_normalize_sorts_dedupes_clamps_and_caps():
    g = normalize([("a", 0.2), ("b", 0.9), ("a", 0.5), ("c", -1)])
    assert [x.intent for x in g] == ["b", "a", "c"]
    assert g[2].score == 0.0
    assert normalize([("a", 0.8), ("b", 0.8)]) == (Guess("a", 0.5), Guess("b", 0.5))


def test_classify_sends_schema_and_cached_intent_list(tmp_path: Path):
    client = make_client(tmp_path, ANSWER)
    c = IntentClassifier(client, CATALOG).classify("my card never came")
    assert c.top == Guess("card_arrival", 0.7)
    assert [g.intent for g in c.guesses] == [
        "card_arrival",
        "card_delivery_estimate",
        "lost_or_stolen_card",
    ]
    sent = client.sdk.requests[0]
    schema = sent["output_config"]["format"]["schema"]
    assert schema["properties"]["first"]["properties"]["intent"]["enum"] == [
        i.intent for i in CATALOG
    ]
    assert sent["output_config"]["effort"] == "low"
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "card_arrival: If your card hasn't arrived" in sent["system"][0]["text"]
    assert c.result.call_id is not None  # linked to the stored call


def test_classify_rejects_unknown_intent(tmp_path: Path):
    bad = {**ANSWER, "first": {"intent": "made_up", "confidence": 0.9}}
    with pytest.raises(ValueError, match="unknown intents"):
        IntentClassifier(make_client(tmp_path, bad), CATALOG).classify("hi")


def test_catalog_never_uses_excluded_tickets():
    policies = Policies.load(REPO)
    tickets = {
        "train-00001": Ticket("train-00001", "secret canary text", "card_arrival"),
        "train-00002": Ticket("train-00002", "ok example", "card_arrival"),
    }
    splits = {"dev": ["train-00001", "train-00002"]}
    catalog = build_catalog(policies, splits, tickets, exclude={"train-00001"})
    assert len(catalog) == 77
    arrival = next(c for c in catalog if c.intent == "card_arrival")
    assert arrival.examples == ("ok example",)
    assert arrival.description == "If your card hasn't arrived"


def trace(run: str, ticket: str, gold: str, top: str, score: float, **extra: Any) -> dict[str, Any]:
    return {
        "run_id": run,
        "ticket_id": ticket,
        "split": "dev",
        "message": f"msg {ticket}",
        "gold_intent": gold,
        "guesses": [{"intent": top, "score": score}],
        "top_intent": top,
        "top_score": score,
        "correct": gold == top,
        "in_top3": gold == top,
        "cost_usd": 0.002,
        "latency_s": 1.5,
        "cached": False,
        "call_ids": [7],
        **extra,
    }


def test_trace_store_and_dashboard_view(tmp_path: Path):
    store = TraceStore(tmp_path / "runs/calls.db")
    store.write(trace("r1", "t1", "card_arrival", "card_arrival", 0.97))
    store.write(trace("r1", "t2", "card_arrival", "card_delivery_estimate", 0.6))
    store.write(trace("r1", "t3", "lost_or_stolen_card", "lost_or_stolen_card", 0.9))
    store.write(
        trace("r1", "t3", "lost_or_stolen_card", "lost_or_stolen_card", 0.9)
    )  # rerun replaces
    assert store.done_ticket_ids("r1") == {"t1", "t2", "t3"}

    view = agent_overview(tmp_path, "r1")
    assert view["run"]["tickets"] == 3
    assert view["run"]["accuracy"] == pytest.approx(2 / 3)
    assert view["run"]["cost_per_1000"] == pytest.approx(2.0)
    assert view["confusions"] == [
        {"gold_intent": "card_arrival", "top_intent": "card_delivery_estimate", "n": 1}
    ]
    assert {b["bucket"] for b in view["buckets"]} == {"0.50-0.80", "0.80-0.95", "0.95-1.00"}

    wrong = trace_page(tmp_path, "r1", outcome="wrong")
    assert wrong["total"] == 1 and wrong["rows"][0]["ticket_id"] == "t2"
    assert trace_page(tmp_path, "r1", intent="lost_or_stolen_card")["total"] == 1
    detail = trace_detail(tmp_path, wrong["rows"][0]["id"])
    assert detail["guesses"][0]["intent"] == "card_delivery_estimate" and detail["call_ids"] == [7]


def test_agent_view_without_runs(tmp_path: Path):
    assert agent_overview(tmp_path) == {"runs": [], "run": None}

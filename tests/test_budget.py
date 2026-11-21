"""The spending guard: no API calls past the budget, cache hits stay free, runs resume cleanly."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent.batch import estimate, run_batch
from agent.catalog import IntentInfo
from agent.classify_llm import IntentClassifier
from agent.pipeline import Agent
from agent.trace import TraceStore
from llm.client import BudgetExceeded, CostLedger, LLMClient, ResponseCache
from llm.config import ModelPrice, ModelsConfig
from policy.store import Policies
from sim.banking77 import Ticket

REPO = Path(__file__).resolve().parents[1]
ANSWER = {
    "first": {"intent": "card_arrival", "confidence": 0.9},
    "second": {"intent": "card_linking", "confidence": 0.05},
    "third": {"intent": "age_limit", "confidence": 0.05},
}


class FakeSDK:
    def __init__(self) -> None:
        self.calls = 0
        self.messages = SimpleNamespace(create=self.create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **params: Any) -> Any:
        self.calls += 1
        data = {
            "model": params["model"],
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": json.dumps(ANSWER)}],
            # 1M input tokens at $1/1M: exactly $1.00 per call, easy to reason about
            "usage": {"input_tokens": 1_000_000, "output_tokens": 0},
        }
        return SimpleNamespace(to_dict=lambda: data)


def make(tmp_path: Path, budget: float | None) -> LLMClient:
    config = ModelsConfig(
        roles={"agent": "m", "judge": "j"},
        models={
            "m": ModelPrice(input=1.0, output=1.0, cache_write=1.0, cache_read=0.1),
            "j": ModelPrice(input=1.0, output=1.0, cache_write=1.0, cache_read=0.1),
        },
        cache_dir=tmp_path / "cache",
    )
    return LLMClient(
        config,
        sdk=FakeSDK(),
        cache=ResponseCache(config.cache_dir),
        ledger=CostLedger(budget_usd=budget),
    )


def test_no_api_call_once_the_budget_is_spent(tmp_path: Path):
    client = make(tmp_path, budget=2.0)
    client.complete("a", role="agent")
    client.complete("b", role="agent")  # spent $2.00 now
    with pytest.raises(BudgetExceeded, match="budget"):
        client.complete("c", role="agent")
    assert client.sdk.calls == 2


def test_cache_hits_are_allowed_past_the_budget(tmp_path: Path):
    client = make(tmp_path, budget=1.0)
    client.complete("a", role="agent")
    again = client.complete("a", role="agent")  # free, served from cache
    assert again.cached and client.sdk.calls == 1


def test_no_budget_means_no_limit(tmp_path: Path):
    client = make(tmp_path, budget=None)
    for i in range(5):
        client.complete(str(i), role="agent")
    assert client.sdk.calls == 5


def test_batch_stops_cleanly_and_resumes(tmp_path: Path, capsys):
    policies = Policies.load(REPO)
    catalog = [IntentInfo(i, policies.section(i, "v1").heading, ()) for i in policies.intents]
    tickets = {f"t{i}": Ticket(f"t{i}", f"message {i}", "card_arrival") for i in range(6)}
    ids = sorted(tickets)
    traces = TraceStore(tmp_path / "calls.db")

    client = make(tmp_path, budget=3.0)
    agent = Agent(IntentClassifier(client, catalog), None, policies)
    run_batch(agent, tickets, ids, run_id="r", split="dev", traces=traces, workers=1)
    done = traces.done_ticket_ids("r")
    assert len(done) == 3 and client.sdk.calls == 3
    assert traces.page("r", outcome="error")["total"] == 0  # stopped, not failed
    assert "STOPPED: budget reached; 3 tickets left" in capsys.readouterr().out

    more = make(tmp_path, budget=10.0)
    agent = Agent(IntentClassifier(more, catalog), None, policies)
    run_batch(agent, tickets, ids, run_id="r", split="dev", traces=traces, workers=1)
    assert traces.done_ticket_ids("r") == set(ids) and more.sdk.calls == 3


def test_estimate_uses_past_cost_per_ticket(tmp_path: Path):
    traces = TraceStore(tmp_path / "calls.db")
    assert estimate(traces, "m", replies=False, n=100) is None
    for i, cost in enumerate([0.001, 0.003]):
        traces.write(
            {
                "run_id": "r",
                "ticket_id": f"t{i}",
                "split": "dev",
                "message": "x",
                "gold_intent": "a",
                "guesses": [],
                "top_intent": "a",
                "top_score": 1.0,
                "correct": True,
                "in_top3": True,
                "model": "m",
                "cost_usd": cost,
            }
        )
    assert estimate(traces, "m", replies=False, n=100) == pytest.approx(0.2)
    assert estimate(traces, "m", replies=True, n=100) is None

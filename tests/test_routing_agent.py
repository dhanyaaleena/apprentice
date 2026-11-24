"""The agent with a router: confident tickets skip the LLM classifier and get the cheap writer;
the rest take the large model's path; both are traced."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from agent.pipeline import Agent
from policy.store import Policies
from sim.banking77 import Ticket

REPO = Path(__file__).resolve().parents[1]
POLICIES = Policies.load(REPO)
USAGE = SimpleNamespace(
    input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0
)


def result(model, cost):
    return SimpleNamespace(
        model=model, usage=USAGE, cost_usd=cost, latency_s=0.1, cached=False, call_id=1
    )


class FakeClassifier:
    def __init__(self):
        self.calls = 0

    def classify(self, text, examples, rules):
        self.calls += 1
        g = SimpleNamespace(intent="card_arrival", score=0.9)
        return SimpleNamespace(guesses=[g], top=g, result=result("big", 0.002))


class FakeWriter:
    def __init__(self, name):
        self.name, self.calls = name, 0

    def draft(self, message, section, allowed):
        self.calls += 1
        return SimpleNamespace(
            reply=f"{self.name} reply",
            cited=True,
            action=None,
            action_reason=None,
            result=result(self.name, 0.001),
        )


class FakeRouter:
    model, week = "combined", 3

    def decide(self, small, ids, texts):
        sure = "sure" in texts[0]
        return [
            {
                "ticket_id": ids[0],
                "intent": "card_arrival",
                "confidence": 0.97 if sure else 0.3,
                "use_small": sure,
            }
        ]


def agent():
    big, cheap = FakeWriter("big"), FakeWriter("cheap")
    a = Agent(
        FakeClassifier(), big, POLICIES, router=FakeRouter(), small=object(), cheap_writer=cheap
    )
    return a, big, cheap


def test_confident_ticket_skips_the_classifier_and_uses_the_cheap_writer():
    a, big, cheap = agent()
    t = a.handle(Ticket("t1", "sure: where is my card", "card_arrival"), run_id="r", split="s")
    assert a.classifier.calls == 0 and cheap.calls == 1 and big.calls == 0
    assert t["route"] == "small" and t["router"] == "combined-week3"
    assert t["top_intent"] == "card_arrival" and t["correct"] and t["model"] == "small:combined"
    assert t["cost_usd"] == 0.001 and t["reply"] == "cheap reply"


def test_unsure_ticket_takes_the_large_path_and_records_the_small_guess():
    a, big, cheap = agent()
    t = a.handle(Ticket("t2", "hmm my card", "card_arrival"), run_id="r", split="s")
    assert a.classifier.calls == 1 and big.calls == 1 and cheap.calls == 0
    assert t["route"] == "large" and t["small_confidence"] == 0.3
    assert t["model"] == "big" and t["cost_usd"] == 0.003


def test_without_a_router_nothing_changes():
    a = Agent(FakeClassifier(), FakeWriter("big"), POLICIES)
    t = a.handle(Ticket("t3", "where is my card", "card_arrival"), run_id="r", split="s")
    assert "route" not in t and a.classifier.calls == 1

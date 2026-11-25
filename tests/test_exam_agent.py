"""The weekly exam answers like the agent: small model when its router is sure, else the large
model with the memory's examples and rules; a frozen agent is the plain classifier."""

from __future__ import annotations

from types import SimpleNamespace

from eval.weekly import answer_as_agent
from sim.banking77 import Ticket

T = Ticket("e1", "where is my card", "card_arrival")


class Clf:
    def __init__(self):
        self.seen = []

    def classify(self, text, examples=None, rules=""):
        self.seen.append((examples, rules))
        top = SimpleNamespace(intent="card_arrival", score=0.8)
        return SimpleNamespace(top=top, result=SimpleNamespace(cost_usd=0.0002))


class Router:
    def __init__(self, sure):
        self.sure = sure

    def decide(self, small, ids, texts):
        return [{"intent": "card_linking", "confidence": 0.99, "use_small": self.sure}]


def agent(**kw):
    base = dict(
        classifier=Clf(),
        router=None,
        small=None,
        index=None,
        memory=None,
        examples_per_ticket=5,
        calibrator=None,
    )
    return SimpleNamespace(**{**base, **kw})


def test_frozen_agent_is_the_plain_classifier():
    a = agent()
    assert answer_as_agent(a, T) == ("card_arrival", 0.8, 0.0002, False)
    assert a.classifier.seen == [([], "")]


def test_memory_examples_and_rules_reach_the_classifier():
    index = SimpleNamespace(top=lambda text, k, exclude_ticket: [{"intent": "x"}])
    memory = SimpleNamespace(rules=[{"text": "A -> b."}])
    a = agent(index=index, memory=memory)
    answer_as_agent(a, T)
    examples, rules = a.classifier.seen[0]
    assert examples == [{"intent": "x"}] and "A -> b." in rules


def test_confident_small_model_answers_without_an_llm_call():
    a = agent(router=Router(sure=True), small=object())
    assert answer_as_agent(a, T) == ("card_linking", 0.99, 0.0, True)
    assert a.classifier.seen == []
    b = agent(router=Router(sure=False), small=object())
    assert answer_as_agent(b, T)[3] is False and len(b.classifier.seen) == 1

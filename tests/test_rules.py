"""Rules from repeated mix-ups: finding, writing (fake model), caps, pruning, prompt placement."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agent.catalog import IntentInfo
from agent.classify_llm import IntentClassifier
from llm.client import LLMClient, ResponseCache
from llm.config import ModelPrice, ModelsConfig
from memory.rules import (
    RuleWriter,
    find_mixups,
    merge_rules,
    prompt_tokens,
    prune,
    rule_id,
    rules_block,
    usage,
)
from policy.store import Policies

REPO = Path(__file__).resolve().parents[1]
POLICIES = Policies.load(REPO)


def lab(tid: str, right: str, agent: str, week: int = 1) -> dict:
    return {
        "ticket_id": tid,
        "reviewer_intent": right,
        "agent_intent": agent,
        "corrected": int(right != agent),
        "week": week,
    }


LABELS = [
    lab("t1", "card_arrival", "card_delivery_estimate"),
    lab("t2", "card_delivery_estimate", "card_arrival"),  # same pair, other direction
    lab("t3", "card_arrival", "card_delivery_estimate", 2),
    lab("t4", "pin_blocked", "card_not_working"),
    lab("t5", "pin_blocked", "card_not_working"),
    lab("t6", "age_limit", "age_limit"),  # approved, not a correction
]


def test_mixups_count_unordered_pairs_and_need_three():
    found = find_mixups(LABELS, min_count=3)
    assert len(found) == 1 and found[0]["intents"] == ["card_arrival", "card_delivery_estimate"]
    assert found[0]["count"] == 3
    assert len(find_mixups(LABELS, min_count=2)) == 2


class FakeSDK:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.messages = SimpleNamespace(create=self.create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **params: Any) -> Any:
        self.requests.append(params)
        props = params["output_config"]["format"]["schema"]["properties"]
        answer = (
            {
                "rule": "Ordered card not here yet -> card_arrival; asking how long -> "
                "card_delivery_estimate."
            }
            if "rule" in props
            else {
                r: {"intent": "card_arrival", "confidence": 0.5}
                for r in ("first", "second", "third")
            }
        )
        data = {
            "model": params["model"],
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": json.dumps(answer)}],
            "usage": {"input_tokens": 300, "output_tokens": 40},
        }
        return SimpleNamespace(to_dict=lambda: data)


def client(tmp_path: Path) -> LLMClient:
    config = ModelsConfig(
        roles={"agent": "a", "rule_writer": "a", "judge": "j"},
        models={"a": ModelPrice(0.1, 0.5, 0.125, 0.01), "j": ModelPrice(4, 20, 5, 0.2)},
        cache_dir=tmp_path / "cache",
    )
    return LLMClient(config, sdk=FakeSDK(), cache=ResponseCache(config.cache_dir))


def test_rule_writer_sees_both_intents_and_real_messages(tmp_path: Path):
    c = client(tmp_path)
    mixup = find_mixups(LABELS, 3)[0]
    msgs = {"t1": "my card never came", "t2": "how long until it ships", "t3": "still no card"}
    rule = RuleWriter(c, POLICIES).write(mixup, msgs, week=2)
    assert rule["id"] == rule_id(["card_delivery_estimate", "card_arrival"])
    assert rule["text"].startswith("Ordered card") and rule["count"] == 3 and rule["week"] == 2
    sent = c.sdk.requests[0]
    content = sent["messages"][0]["content"]
    assert 'labelled card_arrival: "my card never came"' in content
    assert POLICIES.section("card_delivery_estimate", "v1").heading in content
    assert sent["model"] == "a"  # the rule_writer role


def test_merge_keeps_one_rule_per_pair_and_caps_by_frequency():
    old = [{"id": "x", "text": "old", "count": 3}, {"id": "y", "text": "y", "count": 9}]
    new = [{"id": "x", "text": "new", "count": 5}, {"id": "z", "text": "z", "count": 1}]
    merged = merge_rules(old, new, max_rules=2)
    assert [r["id"] for r in merged] == ["y", "x"] and merged[1]["text"] == "new"


def test_usage_and_pruning():
    rules = [
        {"id": "r1", "intents": ["card_arrival", "card_delivery_estimate"]},
        {"id": "r2", "intents": ["pin_blocked", "card_not_working"]},
        {"id": "r3", "intents": ["age_limit", "country_support"]},
    ]
    traces = [{"ticket_id": f"a{i}", "top_intent": "card_arrival"} for i in range(8)]
    traces += [{"ticket_id": f"p{i}", "top_intent": "card_not_working"} for i in range(6)]
    labels = [lab(f"p{i}", "pin_blocked", "card_not_working") for i in range(5)]
    stats = usage(rules, traces, labels)
    assert stats["r1"] == {"fired": 8, "overridden": 0}
    assert stats["r2"] == {"fired": 6, "overridden": 5}
    kept, dropped = prune(rules, stats)
    assert [r["id"] for r in kept] == ["r1"]
    assert {r["id"]: r["pruned_because"] for r in dropped} == {
        "r2": "kept being overridden",
        "r3": "never fired",
    }


def test_rules_go_into_a_second_cached_system_block(tmp_path: Path):
    clf = IntentClassifier(client(tmp_path), [IntentInfo("card_arrival", "d", ())])
    plain = clf.system_blocks()
    assert len(plain) == 1 and "cache_control" in plain[0]
    block = rules_block([{"text": "A -> x; B -> y."}])
    with_rules = clf.system_blocks(block)
    assert len(with_rules) == 2 and "cache_control" not in with_rules[0]
    assert with_rules[1]["text"] == block and "cache_control" in with_rules[1]
    assert rules_block([]) == ""


def test_prompt_tokens_grow_with_rules():
    none = prompt_tokens([], 5)
    some = prompt_tokens([{"text": "x" * 400}] * 10, 5)
    assert none["rules"] == 0 and some["rules"] > 1000
    assert some["total_added"] == some["rules"] + some["examples_per_ticket"]

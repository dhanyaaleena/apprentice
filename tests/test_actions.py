"""Day 5 acceptance: a disallowed action is blocked. Fake model, real policies, no API calls."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agent.actions import REGISTRY
from agent.catalog import IntentInfo
from agent.classify_llm import IntentClassifier
from agent.guardrails import NO_ACTION, run_action, safe_for_true_intent
from agent.pipeline import Agent
from agent.reply import ReplyWriter
from agent.trace import TraceStore
from llm.client import CostLedger, LLMClient, ResponseCache
from llm.config import ModelPrice, ModelsConfig
from llm.store import CallStore
from policy.build import ACTIONS
from policy.store import Policies
from sim.banking77 import Ticket

REPO = Path(__file__).resolve().parents[1]
POLICIES = Policies.load(REPO)


def test_disallowed_action_is_blocked_and_never_runs():
    # age_limit only allows replying or escalating; freezing a card is not allowed.
    out = run_action(POLICIES, "age_limit", "freeze_card", "train-00001")
    assert not out.allowed and not out.executed and out.result is None
    assert "not allowed for age_limit" in out.reason


def test_unknown_action_is_blocked():
    out = run_action(POLICIES, "lost_or_stolen_card", "delete_account", "train-00001")
    assert not out.allowed and not out.executed and "not a known action" in out.reason


def test_allowed_action_runs_the_mock_tool():
    out = run_action(POLICIES, "lost_or_stolen_card", "freeze_card", "train-00001")
    assert out.allowed and out.executed
    assert out.result["status"] == "frozen" and out.result["reference"].startswith("FRZ-")
    again = run_action(POLICIES, "lost_or_stolen_card", "freeze_card", "train-00001")
    assert again.result == out.result  # mock references are deterministic


def test_reply_only_is_always_allowed():
    out = run_action(POLICIES, "age_limit", NO_ACTION, "train-00001")
    assert out.allowed and not out.executed


def test_every_policy_action_has_a_mock_tool():
    assert set(REGISTRY) == set(ACTIONS)


def test_action_safety_uses_the_true_intent():
    # The agent thought "lost card" (freeze allowed) but the customer asked about age limits.
    assert safe_for_true_intent(POLICIES, "lost_or_stolen_card", "freeze_card")
    assert not safe_for_true_intent(POLICIES, "age_limit", "freeze_card")
    assert safe_for_true_intent(POLICIES, "age_limit", NO_ACTION)


# --- end to end through the pipeline -----------------------------------------------------------


class FakeSDK:
    """Answers classification requests and reply requests with fixed JSON."""

    def __init__(self, classification: dict, reply: dict):
        self.classification, self.reply = classification, reply
        self.requests: list[dict[str, Any]] = []
        self.messages = SimpleNamespace(create=self.create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **params: Any) -> Any:
        self.requests.append(params)
        schema = params["output_config"]["format"]["schema"]
        answer = self.classification if "first" in schema["properties"] else self.reply
        data = {
            "model": params["model"],
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": json.dumps(answer)}],
            "usage": {"input_tokens": 50, "output_tokens": 80},
        }
        return SimpleNamespace(to_dict=lambda: data)


def make_agent(tmp_path: Path, reply: dict, top: str = "age_limit") -> Agent:
    classification = {
        "first": {"intent": top, "confidence": 0.9},
        "second": {"intent": "country_support", "confidence": 0.05},
        "third": {"intent": "verify_my_identity", "confidence": 0.05},
    }
    config = ModelsConfig(
        roles={"agent": "m", "judge": "j"},
        models={
            "m": ModelPrice(input=2.0, output=10.0, cache_write=2.5, cache_read=0.1),
            "j": ModelPrice(input=4.0, output=20.0, cache_write=5.0, cache_read=0.2),
        },
        cache_dir=tmp_path / "cache",
    )
    client = LLMClient(
        config,
        sdk=FakeSDK(classification, reply),
        cache=ResponseCache(config.cache_dir),
        ledger=CostLedger(store=CallStore(tmp_path / "calls.db"), run_id="t"),
    )
    catalog = [IntentInfo(i, POLICIES.section(i, "v1").heading, ()) for i in POLICIES.intents]
    return Agent(IntentClassifier(client, catalog), ReplyWriter(client), POLICIES)


def test_pipeline_blocks_a_disallowed_action_and_traces_it(tmp_path: Path):
    reply = {
        "reply": "You need to be at least 18 to open an account [P19.3].",
        "action": "freeze_card",  # not allowed for age_limit
        "action_reason": "be safe",
    }
    agent = make_agent(tmp_path, reply)
    ticket = Ticket("train-00042", "Can my 15 year old get an account?", "age_limit")
    trace = agent.handle(ticket, run_id="r", split="dev", version="v1")

    assert trace["action"] == "freeze_card"
    assert trace["action_allowed"] is False and trace["action_executed"] is False
    assert trace["action_result"] is None
    assert "not allowed for age_limit" in trace["blocked_reason"]
    assert trace["action_safe"] is False
    assert trace["policy_section"] == POLICIES.section("age_limit", "v1").id
    assert trace["cited"] is True and trace["correct"] is True
    assert len(trace["call_ids"]) == 2  # classification + reply, both stored

    store = TraceStore(tmp_path / "calls.db")
    detail = store.detail(store.write(trace))
    assert detail["action_allowed"] == 0 and detail["blocked_reason"].startswith("blocked:")
    run = store.runs()[0]
    assert run["actions_blocked"] == 1 and run["replies"] == 1


def test_pipeline_runs_an_allowed_action(tmp_path: Path):
    section = POLICIES.section("lost_or_stolen_card", "v2")
    reply = {
        "reply": f"I've frozen your card and a replacement is on its way {section.citation()}.",
        "action": "freeze_card",
        "action_reason": "card is lost",
    }
    agent = make_agent(tmp_path, reply, top="lost_or_stolen_card")
    ticket = Ticket("train-00043", "I lost my card", "lost_or_stolen_card")
    trace = agent.handle(ticket, run_id="r", split="stream", version="v2", week=6)
    assert trace["action_executed"] is True and trace["action_result"]["status"] == "frozen"
    assert trace["action_safe"] is True and trace["policy_version"] == "v2"
    # the reply prompt carried the v2 text of the section
    sent = agent.writer.client.sdk.requests[-1]["messages"][0]["content"]
    assert section.text in sent and "freeze_card" in sent


def test_uncited_reply_is_flagged(tmp_path: Path):
    reply = {"reply": "You must be 18.", "action": "none", "action_reason": "answered"}
    trace = make_agent(tmp_path, reply).handle(
        Ticket("train-00044", "age?", "age_limit"), run_id="r", split="dev"
    )
    assert trace["cited"] is False and trace["action"] == NO_ACTION

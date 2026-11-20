"""LLMClient tests. A fake SDK stands in for the API: no test here makes a network call."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llm.client import CostLedger, LLMClient, ResponseCache, Usage, request_hash
from llm.config import ModelPrice, ModelsConfig, load_models_config
from llm.store import CallStore

REPO = Path(__file__).resolve().parents[1]


class FakeMessage:
    def __init__(self, data: dict[str, Any]):
        self._data = data

    def to_dict(self) -> dict[str, Any]:
        return self._data


class FakeEndpoint:
    def __init__(self, sdk: FakeSDK):
        self.sdk = sdk

    def create(self, **params: Any) -> FakeMessage:
        self.sdk.requests.append(params)
        return FakeMessage(self.sdk.next_response(params))


class FakeSDK:
    def __init__(self, served_model: str | None = None, usage: dict[str, int] | None = None):
        self.requests: list[dict[str, Any]] = []
        self.served_model = served_model
        self.usage = usage or {"input_tokens": 1000, "output_tokens": 200}
        self.messages = FakeEndpoint(self)
        self.beta = SimpleNamespace(messages=FakeEndpoint(self))

    def next_response(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": self.served_model or params["model"],
            "stop_reason": "end_turn",
            "content": [
                {"type": "thinking", "thinking": ""},
                {"type": "text", "text": "card_arrival"},
            ],
            "usage": self.usage,
        }


def make_config(tmp_path: Path) -> ModelsConfig:
    return ModelsConfig(
        roles={"agent": "big", "cheap_reply": "small", "judge": "judge"},
        models={
            "big": ModelPrice(input=2.0, output=10.0, cache_write=2.5, cache_read=0.1),
            "small": ModelPrice(input=0.1, output=0.5, cache_write=0.125, cache_read=0.01),
            "judge": ModelPrice(
                input=4.0, output=20.0, cache_write=5.0, cache_read=0.2, fallbacks="default"
            ),
        },
        cache_dir=tmp_path / "cache",
    )


@pytest.fixture
def client(tmp_path: Path) -> LLMClient:
    config = make_config(tmp_path)
    return LLMClient(config, sdk=FakeSDK(), cache=ResponseCache(config.cache_dir))


def test_cost_is_computed_from_config_prices():
    usage = Usage(
        input_tokens=1000,
        output_tokens=200,
        cache_creation_input_tokens=400,
        cache_read_input_tokens=5000,
    )
    price = ModelPrice(input=2.0, output=10.0, cache_write=2.5, cache_read=0.1)
    # 1000*2 + 200*10 + 400*2.5 + 5000*0.1 = 5500 per 1M tokens
    assert usage.cost_usd(price) == pytest.approx(0.0055)


def test_result_reports_tokens_cost_and_text(client: LLMClient):
    r = client.complete("where is my card?", role="agent", max_tokens=256)
    assert r.text == "card_arrival"  # thinking blocks are skipped
    assert r.usage.input_tokens == 1000 and r.usage.output_tokens == 200
    assert r.cost_usd == pytest.approx((1000 * 2.0 + 200 * 10.0) / 1e6)
    assert r.model == r.requested_model == "big"
    assert not r.cached


def test_repeated_call_hits_cache_and_keeps_list_cost(client: LLMClient):
    first = client.complete("where is my card?", role="agent", max_tokens=256)
    second = client.complete("where is my card?", role="agent", max_tokens=256)
    assert len(client.sdk.requests) == 1
    assert second.cached and not first.cached
    # Metrics must not change on replay: cost and latency are the original call's.
    assert second.cost_usd == first.cost_usd
    assert second.latency_s == first.latency_s
    ledger = client.ledger
    assert (ledger.calls, ledger.api_calls, ledger.cache_hits) == (2, 1, 1)
    assert ledger.cost_usd == pytest.approx(2 * first.cost_usd)
    assert ledger.spent_usd == pytest.approx(first.cost_usd)


def test_cache_survives_a_new_client(tmp_path: Path):
    config = make_config(tmp_path)
    LLMClient(config, sdk=FakeSDK(), cache=ResponseCache(config.cache_dir)).complete(
        "hi", role="agent"
    )
    sdk = FakeSDK()
    r = LLMClient(config, sdk=sdk, cache=ResponseCache(config.cache_dir)).complete(
        "hi", role="agent"
    )
    assert r.cached and sdk.requests == []


@pytest.mark.parametrize(
    "change",
    [
        {"messages": "something else"},
        {"role": "cheap_reply"},
        {"max_tokens": 512},
        {"system": "be brief"},
        {"effort": "high"},
    ],
)
def test_any_request_change_misses_the_cache(client: LLMClient, change: dict[str, Any]):
    base = {"messages": "where is my card?", "role": "agent", "max_tokens": 256}
    client.complete(**base)
    client.complete(**{**base, **change})
    assert len(client.sdk.requests) == 2


def test_hash_ignores_dict_key_order():
    a = {"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": "x"}]}
    b = {"messages": [{"content": "x", "role": "user"}], "max_tokens": 1, "model": "m"}
    assert request_hash(a) == request_hash(b)


def test_without_cache_every_call_reaches_the_api(tmp_path: Path):
    client = LLMClient(make_config(tmp_path), sdk=FakeSDK(), cache=None)
    client.complete("hi", role="agent")
    client.complete("hi", role="agent")
    assert len(client.sdk.requests) == 2


def test_effort_goes_into_output_config(client: LLMClient):
    client.complete("hi", role="agent", effort="low")
    assert client.sdk.requests[0]["output_config"] == {"effort": "low"}


def test_fallback_models_use_the_beta_endpoint(client: LLMClient):
    client.complete("hi", role="judge")
    sent = client.sdk.requests[0]
    assert sent["fallbacks"] == "default"
    assert sent["betas"] == ["server-side-fallback-2026-07-01"]


def test_fallback_is_priced_at_the_serving_model(tmp_path: Path):
    config = make_config(tmp_path)
    client = LLMClient(config, sdk=FakeSDK(served_model="big"), cache=None)
    r = client.complete("hi", role="judge")
    assert r.requested_model == "judge" and r.model == "big"
    assert r.cost_usd == pytest.approx((1000 * 2.0 + 200 * 10.0) / 1e6)


def test_role_or_model_but_not_both(client: LLMClient):
    with pytest.raises(ValueError):
        client.complete("hi")
    with pytest.raises(ValueError):
        client.complete("hi", role="agent", model="big")
    with pytest.raises(KeyError):
        client.complete("hi", role="nope")


def test_every_call_is_stored_with_its_question_and_answer(tmp_path: Path):
    config = make_config(tmp_path)
    store = CallStore(tmp_path / "calls.db")
    ledger = CostLedger(store=store, run_id="r1")
    client = LLMClient(config, sdk=FakeSDK(), cache=ResponseCache(config.cache_dir), ledger=ledger)
    client.complete("where is my card?", role="agent", system="be brief")
    client.complete("where is my card?", role="agent", system="be brief")

    rows = store.recent()
    assert [r["cached"] for r in rows] == [1, 0]  # newest first
    assert all(r["run_id"] == "r1" and r["role"] == "agent" for r in rows)
    assert rows[0]["prompt_preview"] == "where is my card?"
    assert rows[0]["reply_preview"] == "card_arrival"

    detail = store.detail(rows[1]["id"])
    assert detail["request"]["system"] == "be brief"
    assert detail["request"]["messages"][0]["content"] == "where is my card?"
    assert detail["response"]["content"][-1]["text"] == "card_arrival"


def test_cache_entry_keeps_the_request(tmp_path: Path):
    config = make_config(tmp_path)
    cache = ResponseCache(config.cache_dir)
    r = LLMClient(config, sdk=FakeSDK(), cache=cache).complete("hi", role="agent")
    assert cache.get(r.request_hash)["request"]["messages"] == [{"role": "user", "content": "hi"}]


def test_long_prompts_are_shortened_in_the_preview(client: LLMClient):
    r = client.complete("x" * 1000, role="agent")
    assert len(r.trace_fields()["prompt_preview"]) == 200


def test_repo_models_config_is_valid():
    config = load_models_config(REPO / "config" / "models.yaml")
    assert config.model_for("judge") != config.model_for("agent")
    for role in ("agent", "cheap_reply", "rule_writer", "judge"):
        assert config.model_for(role) in config.models


# --- Gemini backend ---------------------------------------------------------------------------


class FakeInteractions:
    def __init__(self, status: str = "completed"):
        self.bodies: list[dict[str, Any]] = []
        self.status = status

    def create(self, **body: Any) -> Any:
        self.bodies.append(body)
        usage = SimpleNamespace(
            total_input_tokens=9000,
            total_cached_tokens=8500,
            total_output_tokens=40,
            total_thought_tokens=60,
        )
        return SimpleNamespace(
            id="int-1", status=self.status, output_text='{"ok": true}', usage=usage, errors=None
        )


def gemini_client(tmp_path: Path, status: str = "completed") -> LLMClient:
    config = ModelsConfig(
        roles={"agent": "g", "judge": "big"},
        models={
            "g": ModelPrice(
                input=0.25, output=1.50, cache_write=0.25, cache_read=0.025, provider="google"
            ),
            "big": ModelPrice(input=2.0, output=10.0, cache_write=2.5, cache_read=0.1),
        },
        cache_dir=tmp_path / "cache",
    )
    client = LLMClient(config, sdk=FakeSDK(), cache=ResponseCache(config.cache_dir))
    client._gemini = SimpleNamespace(interactions=FakeInteractions(status))
    return client


def test_gemini_request_translation_and_cost(tmp_path: Path):
    client = gemini_client(tmp_path)
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    r = client.complete(
        "classify this",
        role="agent",
        system=[{"type": "text", "text": "You classify.", "cache_control": {"type": "ephemeral"}}],
        max_tokens=512,
        effort="low",
        output_config={"format": {"type": "json_schema", "schema": schema}},
    )
    body = client.gemini.interactions.bodies[0]
    assert body["input"] == "classify this" and body["system_instruction"] == "You classify."
    assert body["generation_config"] == {"max_output_tokens": 512, "thinking_level": "low"}
    assert body["response_format"]["schema"] == schema
    assert client.sdk.requests == []  # never touched Anthropic
    assert r.text == '{"ok": true}' and r.stop_reason == "end_turn"
    # 500 uncached input, 8,500 cached reads, 40 output + 60 thinking billed as output
    assert (r.usage.input_tokens, r.usage.cache_read_input_tokens, r.usage.output_tokens) == (
        500,
        8500,
        100,
    )
    assert r.cost_usd == pytest.approx((500 * 0.25 + 8500 * 0.025 + 100 * 1.50) / 1e6)
    again = client.complete(
        "classify this",
        role="agent",
        system=[{"type": "text", "text": "You classify.", "cache_control": {"type": "ephemeral"}}],
        max_tokens=512,
        effort="low",
        output_config={"format": {"type": "json_schema", "schema": schema}},
    )
    assert again.cached and len(client.gemini.interactions.bodies) == 1


def test_gemini_truncation_and_failure(tmp_path: Path):
    assert (
        gemini_client(tmp_path, "incomplete").complete("x", role="agent").stop_reason
        == "max_tokens"
    )
    with pytest.raises(RuntimeError, match="failed"):
        gemini_client(tmp_path / "b", "failed").complete("x", role="agent")


def test_repo_config_has_gemini_models():
    config = load_models_config(REPO / "config" / "models.yaml")
    assert config.price("gemini-3.1-flash-lite").provider == "google"
    assert config.price("claude-sonnet-5-5").provider == "anthropic"

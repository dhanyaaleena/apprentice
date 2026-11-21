"""The one way this project calls a model.

- Response cache: every request is keyed by a SHA-256 of its canonical JSON. A repeat request is
  answered from disk, so rerunning an arm or a seed costs nothing.
- Retries: delegated to the Anthropic SDK (`max_retries`), which backs off on 408/409/429/5xx and
  connection errors.
- Accounting: every result carries tokens, cost and latency. `cost_usd` is what the call costs at
  list price whether or not it came from the cache, so experiment metrics (cost per 1,000 tickets,
  latency) don't change when a run is replayed. `CostLedger.spent_usd` is the money actually spent.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from llm.config import ModelPrice, ModelsConfig, load_models_config
from llm.store import DEFAULT_DB, CallStore

log = logging.getLogger(__name__)

CACHE_FORMAT = 1  # bump to invalidate every cached response


class BudgetExceeded(RuntimeError):
    """The run hit its spending limit; no further API calls were made."""


FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> Usage:
        d = d or {}
        return cls(**{k: int(d.get(k) or 0) for k in cls.__dataclass_fields__})

    def cost_usd(self, price: ModelPrice) -> float:
        return (
            self.input_tokens * price.input
            + self.output_tokens * price.output
            + self.cache_creation_input_tokens * price.cache_write
            + self.cache_read_input_tokens * price.cache_read
        ) / 1_000_000


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str  # the model that served the request; differs from requested_model after a fallback
    requested_model: str
    stop_reason: str | None
    usage: Usage
    cost_usd: float  # list-price cost of the original API call
    latency_s: float  # wall time of the original API call
    cached: bool  # True if answered from the local response cache
    request_hash: str
    response: dict[str, Any] = field(repr=False)
    request: dict[str, Any] = field(default_factory=dict, repr=False)
    call_id: int | None = None  # row id in the call store, when one is attached

    def trace_fields(self) -> dict[str, Any]:
        """The fields a per-ticket trace records about a model call."""
        return {
            "prompt_preview": _preview(_prompt_text(self.request)),
            "reply_preview": _preview(self.text),
            "model": self.model,
            "requested_model": self.requested_model,
            "stop_reason": self.stop_reason,
            **asdict(self.usage),
            "cost_usd": self.cost_usd,
            "latency_s": self.latency_s,
            "cached": self.cached,
            "request_hash": self.request_hash,
        }


class ResponseCache:
    """One JSON file per request hash: <dir>/<hash[:2]>/<hash>.json, written atomically."""

    def __init__(self, directory: Path | str):
        self.dir = Path(directory)

    def _path(self, key: str) -> Path:
        return self.dir / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text())

    def put(self, key: str, entry: dict[str, Any]) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(entry, f)
        os.replace(tmp, path)


@dataclass
class CostLedger:
    """Running totals for a process; with a store, every call is also saved to SQLite."""

    store: CallStore | None = None
    run_id: str = "adhoc"
    calls: int = 0
    api_calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0  # list-price cost of every call, cached or not
    spent_usd: float = 0.0  # cost of calls that actually reached the API
    budget_usd: float | None = None  # stop making API calls once spent_usd reaches this
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def check_budget(self) -> None:
        """Raise before an API call if this run has already spent its budget."""
        if self.budget_usd is not None and self.spent_usd >= self.budget_usd:
            raise BudgetExceeded(
                f"run {self.run_id!r} spent ${self.spent_usd:.4f} of its ${self.budget_usd:.2f} "
                "budget; raise it with BUDGET=… to continue (finished tickets are kept)"
            )

    def record(self, result: LLMResult, role: str | None = None) -> int | None:
        """Add a call to the totals (thread-safe). Returns its call-store row id, if stored."""
        with self._lock:
            self.calls += 1
            self.input_tokens += result.usage.input_tokens
            self.output_tokens += result.usage.output_tokens
            self.cost_usd += result.cost_usd
            if result.cached:
                self.cache_hits += 1
            else:
                self.api_calls += 1
                self.spent_usd += result.cost_usd
        if self.store is not None:
            return self.store.record(result, run_id=self.run_id, role=role)
        return None

    def summary(self) -> dict[str, Any]:
        keys = (
            "run_id",
            "calls",
            "api_calls",
            "cache_hits",
            "input_tokens",
            "output_tokens",
            "cost_usd",
            "spent_usd",
        )
        return {k: getattr(self, k) for k in keys}


def request_hash(params: dict[str, Any]) -> str:
    canonical = json.dumps(
        {"format": CACHE_FORMAT, **params}, sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


PREVIEW_CHARS = 200


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= PREVIEW_CHARS else text[: PREVIEW_CHARS - 1] + "…"


def _prompt_text(request: dict[str, Any]) -> str:
    """The text of the last user message, which is what changes from call to call."""
    for message in reversed(request.get("messages", [])):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        return " ".join(b.get("text", "") for b in content or [] if isinstance(b, dict))
    return ""


def _text_of(response: dict[str, Any]) -> str:
    return "".join(
        b.get("text", "") for b in response.get("content", []) if b.get("type") == "text"
    )


class LLMClient:
    def __init__(
        self,
        config: ModelsConfig,
        *,
        sdk: Any = None,
        cache: ResponseCache | None = None,
        ledger: CostLedger | None = None,
    ):
        self.config = config
        self.cache = cache
        self.ledger = ledger if ledger is not None else CostLedger()
        self._sdk = sdk
        self._gemini: Any = None

    @classmethod
    def from_config(
        cls,
        path: Path | str = "config/models.yaml",
        *,
        use_cache: bool = True,
        run_id: str = "adhoc",
        db_path: Path | str | None = DEFAULT_DB,
        budget_usd: float | None = None,
    ) -> LLMClient:
        """`run_id` groups this process's calls in the call store; `db_path=None` disables it.
        `budget_usd` stops API calls once this process has spent that much."""
        config = load_models_config(path)
        return cls(
            config,
            cache=ResponseCache(config.cache_dir) if use_cache else None,
            ledger=CostLedger(
                store=CallStore(db_path) if db_path else None, run_id=run_id, budget_usd=budget_usd
            ),
        )

    @property
    def sdk(self) -> Any:
        if self._sdk is None:  # created lazily so tests and cache hits never need credentials
            import anthropic

            self._sdk = anthropic.Anthropic(
                max_retries=self.config.max_retries, timeout=self.config.timeout_seconds
            )
        return self._sdk

    def complete(
        self,
        messages: str | list[dict[str, Any]],
        *,
        role: str | None = None,
        model: str | None = None,
        system: str | list[dict[str, Any]] | None = None,
        max_tokens: int = 16000,
        effort: str | None = None,
        **extra: Any,
    ) -> LLMResult:
        """Send one Messages request. Pass `role` (see config/models.yaml) or explicit `model`."""
        if (role is None) == (model is None):
            raise ValueError("pass exactly one of role= or model=")
        model_id = model or self.config.model_for(role)  # type: ignore[arg-type]
        price = self.config.price(model_id)

        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        params: dict[str, Any] = {"model": model_id, "max_tokens": max_tokens, "messages": messages}
        if system is not None:
            params["system"] = system
        if effort is not None:
            params["output_config"] = {**extra.pop("output_config", {}), "effort": effort}
        params.update(extra)
        key = request_hash({**params, "fallbacks": price.fallbacks})

        entry = self.cache.get(key) if self.cache else None
        cached = entry is not None
        if entry is None:
            self.ledger.check_budget()  # cache hits are free, so only real calls are checked
            entry = self._call_api(params, price)
            entry["request"] = params
            if self.cache:
                self.cache.put(key, entry)
        elif "request" not in entry and self.cache:
            entry["request"] = params  # backfill entries cached before requests were stored
            self.cache.put(key, entry)

        response = entry["response"]
        served = response.get("model") or model_id
        usage = Usage.from_dict(response.get("usage"))
        # After a refusal fallback the top-level usage is priced at the serving model's rates.
        served_price = self.config.models.get(served, price)
        result = LLMResult(
            text=_text_of(response),
            model=served,
            requested_model=model_id,
            stop_reason=response.get("stop_reason"),
            usage=usage,
            cost_usd=usage.cost_usd(served_price),
            latency_s=float(entry["latency_s"]),
            cached=cached,
            request_hash=key,
            response=response,
            request=params,
        )
        call_id = self.ledger.record(result, role=role)
        if call_id is not None:
            result = replace(result, call_id=call_id)
        log.info(
            "%s %s in=%d out=%d cost=$%.6f latency=%.2fs%s",
            role or "-",
            served,
            usage.input_tokens,
            usage.output_tokens,
            result.cost_usd,
            result.latency_s,
            " (cache hit)" if cached else "",
        )
        if result.stop_reason == "refusal":
            log.warning("request %s was refused: %s", key[:12], response.get("stop_details"))
        return result

    def _call_api(self, params: dict[str, Any], price: ModelPrice) -> dict[str, Any]:
        if price.provider == "google":
            return self._call_gemini(params)
        start = time.perf_counter()
        if price.fallbacks:
            message = self.sdk.beta.messages.create(
                **params, betas=[FALLBACK_BETA], fallbacks=price.fallbacks
            )
        else:
            message = self.sdk.messages.create(**params)
        latency = time.perf_counter() - start
        return {"latency_s": latency, "response": message.to_dict()}

    # --- Gemini ---------------------------------------------------------------------------------

    @property
    def gemini(self) -> Any:
        if self._gemini is None:  # created lazily, like the Anthropic client
            from google import genai

            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("GEMINI_API_KEY is not set; add it to .env")
            self._gemini = genai.Client(api_key=key)
        return self._gemini

    def _call_gemini(self, params: dict[str, Any]) -> dict[str, Any]:
        """Send the same request to Gemini's Interactions API; return a Messages-shaped response.

        Usage is mapped so cost accounting needs no special case: cached prompt tokens become
        cache reads, and thinking tokens are billed as output (Google bills them at output rates).
        """
        messages = params["messages"]
        if len(messages) != 1 or messages[0]["role"] != "user":
            raise NotImplementedError("the Gemini backend supports one user message")
        body: dict[str, Any] = {
            "model": params["model"],
            "input": _plain_text(messages[0]["content"]),
            "generation_config": {"max_output_tokens": params["max_tokens"]},
        }
        if params.get("system"):
            body["system_instruction"] = _plain_text(params["system"])
        output_config = params.get("output_config") or {}
        if output_config.get("effort"):
            body["generation_config"]["thinking_level"] = output_config["effort"]
        if output_config.get("format"):
            body["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
                "schema": output_config["format"]["schema"],
            }

        from google.genai import errors

        start = time.perf_counter()
        for attempt in range(self.config.max_retries + 1):
            try:
                interaction = self.gemini.interactions.create(**body)
                break
            except errors.APIError as e:
                retryable = e.code in (408, 429, 500, 502, 503, 504)
                if not retryable or attempt == self.config.max_retries:
                    raise
                time.sleep(min(2**attempt, 30))
        latency = time.perf_counter() - start

        stop = {"completed": "end_turn", "incomplete": "max_tokens"}.get(interaction.status)
        if stop is None:
            raise RuntimeError(f"Gemini interaction {interaction.status}: {interaction.errors}")
        u = interaction.usage
        total_in = (u.total_input_tokens or 0) if u else 0
        cached = (u.total_cached_tokens or 0) if u else 0
        thought = (u.total_thought_tokens or 0) if u else 0
        out = (u.total_output_tokens or 0) if u else 0
        response = {
            "id": interaction.id,
            "provider": "google",
            "model": params["model"],
            "stop_reason": stop,
            "content": [{"type": "text", "text": interaction.output_text or ""}],
            "usage": {
                "input_tokens": max(total_in - cached, 0),
                "cache_read_input_tokens": cached,
                "cache_creation_input_tokens": 0,
                "output_tokens": out + thought,
                "thought_tokens": thought,
                "reported_input_tokens": total_in,
            },
        }
        return {"latency_s": latency, "response": response}


def _plain_text(content: Any) -> str:
    """Messages content (a string or a list of text blocks) as plain text."""
    if isinstance(content, str):
        return content
    return "\n\n".join(b.get("text", "") for b in content if isinstance(b, dict))

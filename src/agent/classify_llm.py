"""Step 1 of the agent: work out what the customer wants, with the top 3 guesses and scores.

The model answers through a JSON schema whose intent field is an enum of the 77 intents, so it
can't return a label that doesn't exist. Scores are the model's own confidence; Day 6 calibrates
them on dev so that "0.9" really means right about 90% of the time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from agent.catalog import IntentInfo
from llm.client import LLMClient, LLMResult

PROMPT_VERSION = "classify-v1"
RANKS = ("first", "second", "third")

INSTRUCTIONS = """\
You classify customer messages for Larkspur Bank's support team.

Read the customer's message and decide which intent from the list below it expresses. Give your \
three most likely intents, best first, each with a confidence between 0 and 1 that it is the \
correct one. The three confidences should add up to at most 1. Use a high confidence only when \
the message clearly matches one intent; when it could fit several, spread the confidence.

Some intents are close. Read the descriptions and examples carefully, for example:
- card_arrival (a card that was ordered hasn't come) vs card_delivery_estimate (how long \
delivery takes in general)
- the pending_* intents (something hasn't completed yet) vs failed or declined ones

Intents:
"""


@dataclass(frozen=True)
class Guess:
    intent: str
    score: float


@dataclass(frozen=True)
class Classification:
    guesses: tuple[Guess, ...]
    result: LLMResult

    @property
    def top(self) -> Guess:
        return self.guesses[0]


def _schema(intents: list[str]) -> dict:
    guess = {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": intents},
            "confidence": {"type": "number"},
        },
        "required": ["intent", "confidence"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {rank: guess for rank in RANKS},
        "required": list(RANKS),
        "additionalProperties": False,
    }


def user_message(message: str, examples: list[dict] | None = None) -> str:
    """The per-ticket part of the prompt. With no examples it is exactly the Day 4 message, so the
    system prompt (the cached intent list) and earlier cached answers are reused."""
    if not examples:
        return f"Customer message:\n{message}"
    lines = [
        "A reviewer has already labelled these similar messages. Where an earlier guess was "
        "wrong, don't repeat the mistake:"
    ]
    for e in examples:
        wrong = f" (not {e['wrong_guess']})" if e.get("wrong_guess") else ""
        lines.append(f'- "{e["message"]}" -> {e["intent"]}{wrong}')
    return "\n".join(lines) + f"\n\nCustomer message:\n{message}"


def normalize(raw: list[tuple[str, float]]) -> tuple[Guess, ...]:
    """Clamp scores to [0, 1], drop repeated intents, sort best first, cap the total at 1."""
    seen: dict[str, float] = {}
    for intent, score in raw:
        score = min(max(float(score), 0.0), 1.0)
        if intent not in seen:
            seen[intent] = score
    guesses = sorted(seen.items(), key=lambda kv: kv[1], reverse=True)
    total = sum(s for _, s in guesses)
    if total > 1:
        guesses = [(i, s / total) for i, s in guesses]
    return tuple(Guess(i, round(s, 4)) for i, s in guesses)


class IntentClassifier:
    def __init__(
        self,
        client: LLMClient,
        catalog: list[IntentInfo],
        *,
        role: str = "agent",
        effort: str = "low",
        max_tokens: int = 2048,
    ):
        self.client = client
        self.catalog = catalog
        self.intents = [c.intent for c in catalog]
        self.role = role
        self.effort = effort
        self.max_tokens = max_tokens
        self.system = self._system_prompt()
        self.schema = _schema(self.intents)

    def system_blocks(self, rules: str = "") -> list[dict]:
        """The intent list, then the rules if any. Both are the same for every ticket within a
        memory version, so the cache breakpoint sits on the last block: rules are cached too."""
        cache = {"cache_control": {"type": "ephemeral"}}
        if not rules:
            return [{"type": "text", "text": self.system, **cache}]
        return [{"type": "text", "text": self.system}, {"type": "text", "text": rules, **cache}]

    def _system_prompt(self) -> str:
        lines = [INSTRUCTIONS]
        for c in self.catalog:
            examples = "; ".join(f'"{e}"' for e in c.examples)
            lines.append(f"- {c.intent}: {c.description}. Examples: {examples}")
        return "\n".join(lines)

    def classify(
        self, message: str, examples: list[dict] | None = None, rules: str = ""
    ) -> Classification:
        """Top 3 intents. `examples`: similar past tickets a reviewer labelled; `rules`: the
        memory version's rules block. Both come from memory."""
        result = self.client.complete(
            [{"role": "user", "content": user_message(message, examples)}],
            role=self.role,
            system=self.system_blocks(rules),
            max_tokens=self.max_tokens,
            effort=self.effort,
            output_config={"format": {"type": "json_schema", "schema": self.schema}},
        )
        if result.stop_reason in ("refusal", "max_tokens"):
            raise RuntimeError(f"classifier stopped with {result.stop_reason}")
        data = json.loads(result.text)
        raw = [(data[r]["intent"], data[r]["confidence"]) for r in RANKS]
        guesses = normalize(raw)
        unknown = [g.intent for g in guesses if g.intent not in self.intents]
        if unknown:
            raise ValueError(f"model returned unknown intents {unknown}")
        return Classification(guesses, result)

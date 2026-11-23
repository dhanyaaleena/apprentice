"""Rules from repeated mix-ups (PLAN.md Core 1, "Rules").

"When the same mix-up happens 3+ times (say card_arrival vs card_delivery_estimate), an LLM
writes a one-line rule for telling them apart, from those examples. Rules go into the prompt."
"At most 40 rules ... Rules that never fire or keep getting overridden are pruned. Prompt tokens
per version are tracked."

A mix-up is an unordered pair of intents the reviewer corrected the agent between. A rule "fires"
on a ticket when the agent's top guess is one of the rule's two intents; it is "overridden" when it
fired and the reviewer still had to correct the agent within that pair.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

from llm.client import LLMClient
from policy.store import Policies

PROMPT_VERSION = "rules-v1"

INSTRUCTIONS = """\
You write one short rule that helps a support agent tell two customer intents apart. The agent \
keeps confusing them; you get both intents' descriptions and real customer messages a reviewer \
labelled for each.

Write a single sentence of at most 30 words, in the form: "<cue> -> <intent_a>; <cue> -> \
<intent_b>." Use cues that appear in the customer's words, not in the bank's policy. Name both \
intents exactly as given."""

SCHEMA = {
    "type": "object",
    "properties": {"rule": {"type": "string"}},
    "required": ["rule"],
    "additionalProperties": False,
}


def pair_key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b)))  # type: ignore[return-value]


def find_mixups(labels: Sequence[dict[str, Any]], min_count: int = 3) -> list[dict[str, Any]]:
    """Intent pairs corrected at least `min_count` times, most frequent first."""
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for lab in labels:
        if lab["corrected"]:
            by_pair[pair_key(lab["reviewer_intent"], lab["agent_intent"])].append(lab)
    out = [
        {"intents": list(p), "count": len(labs), "labels": labs}
        for p, labs in by_pair.items()
        if len(labs) >= min_count
    ]
    return sorted(out, key=lambda m: (-m["count"], m["intents"]))


def rule_id(intents: Sequence[str]) -> str:
    a, b = pair_key(*intents)
    return f"{a}__vs__{b}"


class RuleWriter:
    def __init__(self, client: LLMClient, policies: Policies, *, effort: str = "low"):
        self.client = client
        self.policies = policies
        self.effort = effort

    def write(self, mixup: dict[str, Any], messages: dict[str, str], week: int) -> dict[str, Any]:
        a, b = mixup["intents"]
        shown: dict[str, list[str]] = {a: [], b: []}
        for lab in mixup["labels"]:
            if lab["reviewer_intent"] in shown and len(shown[lab["reviewer_intent"]]) < 6:
                shown[lab["reviewer_intent"]].append(messages[lab["ticket_id"]])
        lines = []
        for intent in (a, b):
            sec = self.policies.section(intent, "v1")
            lines.append(f"{intent}: {sec.heading}. {sec.text}")
            lines += [f'  labelled {intent}: "{m}"' for m in shown[intent]] or ["  (no examples)"]
        result = self.client.complete(
            [{"role": "user", "content": "\n".join(lines)}],
            role="rule_writer",
            system=[{"type": "text", "text": INSTRUCTIONS, "cache_control": {"type": "ephemeral"}}],
            max_tokens=1024,
            effort=self.effort,
            output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
        )
        if result.stop_reason in ("refusal", "max_tokens"):
            raise RuntimeError(f"rule writer stopped with {result.stop_reason}")
        text = " ".join(json.loads(result.text)["rule"].split())
        return {
            "id": rule_id((a, b)),
            "text": text,
            "intents": [a, b],
            "count": mixup["count"],
            "from_tickets": [lab["ticket_id"] for lab in mixup["labels"]][:20],
            "week": week,
            "cost_usd": result.cost_usd,
        }


def merge_rules(
    old: Sequence[dict[str, Any]], new: Sequence[dict[str, Any]], max_rules: int
) -> list[dict[str, Any]]:
    """Keep one rule per intent pair (a newer rule replaces an older one), capped at the
    `max_rules` most frequent mix-ups."""
    by_id = {r["id"]: r for r in old}
    for r in new:
        by_id[r["id"]] = r
    return sorted(by_id.values(), key=lambda r: (-r.get("count", 0), r["id"]))[:max_rules]


def usage(
    rules: Sequence[dict[str, Any]],
    traces: Sequence[dict[str, Any]],
    labels: Sequence[dict[str, Any]],
) -> dict[str, dict[str, int]]:
    """How often each rule fired and was overridden, from traces and reviewer labels."""
    corrected = {lab["ticket_id"]: lab for lab in labels if lab["corrected"]}
    stats = {r["id"]: {"fired": 0, "overridden": 0} for r in rules}
    pairs = {r["id"]: set(r["intents"]) for r in rules}
    for t in traces:
        for rid, intents in pairs.items():
            if t["top_intent"] in intents:
                stats[rid]["fired"] += 1
                lab = corrected.get(t["ticket_id"])
                if lab and lab["reviewer_intent"] in intents:
                    stats[rid]["overridden"] += 1
    return stats


def prune(
    rules: Sequence[dict[str, Any]],
    stats: dict[str, dict[str, int]],
    *,
    min_fired: int = 1,
    max_override_rate: float = 0.5,
    min_evidence: int = 6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Drop rules that never fired, or that keep getting overridden. Returns (kept, dropped)."""
    kept, dropped = [], []
    for r in rules:
        s = stats.get(r["id"], {"fired": 0, "overridden": 0})
        never = s["fired"] < min_fired
        losing = s["fired"] >= min_evidence and s["overridden"] / s["fired"] > max_override_rate
        if never:
            dropped.append({**r, "pruned_because": "never fired"})
        elif losing:
            dropped.append({**r, "pruned_because": "kept being overridden"})
        else:
            kept.append(r)
    return kept, dropped


def rules_block(rules: Sequence[dict[str, Any]]) -> str:
    """The rules as they appear in the system prompt."""
    if not rules:
        return ""
    lines = ["Rules learned from reviewer corrections (apply them when the message matches):"]
    lines += [f"- {r['text']}" for r in rules]
    return "\n".join(lines)


def prompt_tokens(
    memory_rules: Sequence[dict[str, Any]],
    examples_per_ticket: int = 5,
    mean_example_chars: int = 60,
) -> dict[str, int]:
    """Rough prompt size a memory version adds (about 4 characters per token)."""
    rules_chars = len(rules_block(memory_rules))
    examples_chars = examples_per_ticket * (mean_example_chars + 40) if examples_per_ticket else 0
    return {
        "rules": rules_chars // 4,
        "examples_per_ticket": examples_chars // 4,
        "total_added": (rules_chars + examples_chars) // 4,
    }


def week_count(labels: Sequence[dict[str, Any]]) -> Counter:
    return Counter(lab["week"] for lab in labels)

"""The intent catalog the classifier sees: each of the 77 intents with a description and examples.

Descriptions are the policy section headings. Examples come from the dev set, never from the
tickets being scored (pass those as `exclude`), so the classifier can't see the answers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from policy.store import Policies
from sim.banking77 import Ticket

EXAMPLES_PER_INTENT = 2


@dataclass(frozen=True)
class IntentInfo:
    intent: str
    description: str
    examples: tuple[str, ...]


def build_catalog(
    policies: Policies,
    splits: dict[str, Any],
    tickets: dict[str, Ticket],
    exclude: set[str],
    per_intent: int = EXAMPLES_PER_INTENT,
) -> list[IntentInfo]:
    examples: dict[str, list[str]] = {i: [] for i in policies.intents}
    for ticket_id in sorted(splits["dev"]):
        if ticket_id in exclude:
            continue
        t = tickets[ticket_id]
        if len(examples[t.intent]) < per_intent:
            examples[t.intent].append(t.text)
    return [
        IntentInfo(
            intent=i,
            description=policies.section(i, "v1").heading,
            examples=tuple(examples[i]),
        )
        for i in sorted(policies.intents, key=str.lower)
    ]

"""Retrieve the most similar past corrections for a ticket (PLAN.md Core 1, "Examples").

"Corrected tickets (message, right intent, wrong guess). The 5 most similar are added to each
prompt, found by embedding similarity."
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from memory.embed import Embedder


def corrections_from_labels(
    labels: Sequence[dict[str, Any]], messages: dict[str, str]
) -> list[dict]:
    """Reviewer labels where the agent was wrong, as memory examples."""
    return [
        {
            "ticket_id": lab["ticket_id"],
            "message": messages[lab["ticket_id"]],
            "intent": lab["reviewer_intent"],
            "wrong_guess": lab["agent_intent"],
            "week": lab["week"],
        }
        for lab in labels
        if lab["corrected"] and lab["ticket_id"] in messages
    ]


class ExampleIndex:
    """Cosine-similarity search over a memory version's examples."""

    def __init__(self, examples: Sequence[dict[str, Any]], embedder: Embedder):
        self.examples = list(examples)
        self.embedder = embedder
        self.vectors = (
            embedder.encode([e["message"] for e in self.examples]) if self.examples else None
        )

    def top(self, message: str, k: int = 5, exclude_ticket: str | None = None) -> list[dict]:
        """The k most similar examples, best first, each with its similarity."""
        if self.vectors is None or k <= 0:
            return []
        q = self.embedder.encode([message])[0]
        sims = self.vectors @ q
        out = []
        for i in np.argsort(-sims):
            ex = self.examples[int(i)]
            if exclude_ticket and ex["ticket_id"] == exclude_ticket:
                continue  # never show a ticket its own correction
            out.append({**ex, "similarity": round(float(sims[i]), 4)})
            if len(out) == k:
                break
        return out

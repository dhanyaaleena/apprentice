"""Classify tickets under a given memory version: the `predict` the regression gate needs.

Uses the agent's own classifier, with that version's rules and its most similar examples (never
a ticket's own correction). Every call goes through the cached client, so re-checking a version
on tickets it has already seen is free.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from agent.classify_llm import IntentClassifier
from memory.embed import Embedder
from memory.examples import ExampleIndex
from memory.rules import rules_block
from memory.store import Memory
from sim.banking77 import Ticket


class MemoryPredictor:
    def __init__(
        self,
        classifier: IntentClassifier,
        tickets: dict[str, Ticket],
        embedder: Embedder,
        *,
        examples_per_ticket: int = 5,
        workers: int = 8,
    ):
        self.classifier = classifier
        self.tickets = tickets
        self.embedder = embedder
        self.k = examples_per_ticket
        self.workers = workers
        self._indexes: dict[str, ExampleIndex] = {}

    def _index(self, memory: Memory) -> ExampleIndex:
        if memory.hash not in self._indexes:
            self._indexes[memory.hash] = ExampleIndex(memory.examples, self.embedder)
        return self._indexes[memory.hash]

    def __call__(self, memory: Memory, ids: list[str]) -> dict[str, str]:
        index, rules = self._index(memory), rules_block(memory.rules)

        def one(ticket_id: str) -> tuple[str, Any]:
            text = self.tickets[ticket_id].text
            examples = index.top(text, self.k, exclude_ticket=ticket_id)
            return ticket_id, self.classifier.classify(text, examples, rules).top.intent

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            if ids:  # warm the cached system prompt for this version first
                first = one(ids[0])
                rest = list(pool.map(one, ids[1:]))
                return dict([first, *rest])
        return {}

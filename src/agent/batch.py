"""Run the agent over a list of tickets in parallel, writing one trace per ticket.

Shared by `make classify-dev`, `make answer-dev`, `make calibrate` and `make eval`. The first
ticket runs alone so the cached system prompts are written once; the rest then read the cache.
Tickets that already have a trace in this run are skipped, so an interrupted run resumes for free.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from agent.pipeline import Agent
from agent.trace import TraceStore
from llm.client import LLMClient
from sim.banking77 import Ticket


def use_agent_model(client: LLMClient, model: str | None) -> None:
    """Point the client's `agent` role at another model (it must have a price in models.yaml)."""
    if not model:
        return
    client.config.price(model)  # fails clearly if the model has no price entry
    roles = {**client.config.roles, "agent": model}
    client.config = dataclasses.replace(client.config, roles=roles)


def run_batch(
    agent: Agent,
    tickets: dict[str, Ticket],
    ids: list[str],
    *,
    run_id: str,
    split: str,
    traces: TraceStore,
    version: str = "v1",
    week: int | None = None,
    extra: dict[str, Any] | None = None,
    workers: int = 8,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Trace every ticket in `ids` not yet traced in `run_id`. Returns how many were run."""
    todo = [t for t in ids if t not in traces.done_ticket_ids(run_id)]

    def one(ticket_id: str) -> None:
        t = tickets[ticket_id]
        try:
            trace = agent.handle(t, run_id=run_id, split=split, version=version, week=week)
        except Exception as e:  # keep going; the trace records what failed
            trace = {
                "run_id": run_id,
                "ticket_id": t.id,
                "split": split,
                "week": week,
                "message": t.text,
                "gold_intent": t.intent,
                "guesses": [],
                "top_intent": "",
                "top_score": 0.0,
                "correct": False,
                "in_top3": False,
                "error": f"{type(e).__name__}: {e}",
            }
        traces.write({**trace, **(extra or {})})

    done = 0
    if todo:
        one(todo[0])
        done = 1
        if progress:
            progress(done, len(todo))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(one, t) for t in todo[1:]]):
            f.result()
            done += 1
            if progress and (done % 50 == 0 or done == len(todo)):
                progress(done, len(todo))
    return len(todo)

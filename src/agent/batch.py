"""Run the agent over a list of tickets in parallel, writing one trace per ticket.

Shared by `make classify-dev`, `make answer-dev`, `make calibrate` and `make eval`. The first
ticket runs alone so the cached system prompts are written once; the rest then read the cache.
Tickets that already have a trace in this run are skipped, so an interrupted run resumes for free.
"""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from agent.pipeline import Agent
from agent.trace import TraceStore
from llm.client import BudgetExceeded, LLMClient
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
    stopped = threading.Event()  # set once the run hits its budget

    def one(ticket_id: str) -> None:
        if stopped.is_set():
            return  # left untraced, so the next run picks it up
        t = tickets[ticket_id]
        try:
            trace = agent.handle(t, run_id=run_id, split=split, version=version, week=week)
        except BudgetExceeded:
            stopped.set()
            return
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
            if progress and not stopped.is_set() and (done % 50 == 0 or done == len(todo)):
                progress(done, len(todo))
    if stopped.is_set():
        left = len([t for t in ids if t not in traces.done_ticket_ids(run_id)])
        print(
            f"STOPPED: budget reached; {left} tickets left untraced. Re-run with a higher "
            f"BUDGET to finish (traced tickets are kept and cached calls are free)."
        )
    return len(todo)


def estimate(traces: TraceStore, model: str, replies: bool, n: int) -> float | None:
    """Expected spend for n new tickets, from this model's past cost per ticket (None if unseen)."""
    per_ticket = traces.mean_cost(model, replies)
    return None if per_ticket is None else per_ticket * n


def announce(
    traces: TraceStore, model: str, replies: bool, ids: list[str], run_id: str, budget: float | None
) -> None:
    """Print how many tickets are new, the estimated cost, and the budget, before spending."""
    new = len([t for t in ids if t not in traces.done_ticket_ids(run_id)])
    est = estimate(traces, model, replies, new)
    guess = "no estimate yet (first run of this model)" if est is None else f"about ${est:.2f}"
    cap = "no budget" if budget is None else f"budget ${budget:.2f}"
    print(f"{new} new tickets with {model}: {guess} ({cap}); cached calls are free")

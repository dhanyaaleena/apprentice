"""The weekly exam: after each stream week, classify the fixed 1,000-ticket eval sample with the
agent as it is that week. This is the plan's headline accuracy ("On the weekly eval sample of the
test set"). Classification only: answer quality is judged on the stream's own replies.

For a frozen agent every week's exam is identical, so after week 1 it is served from the cache.
Results go to `weekly_eval` in runs/calls.db, one row per (run, week, ticket).
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from agent.pipeline import Agent
from llm.client import BudgetExceeded
from llm.store import DEFAULT_DB
from sim.banking77 import Ticket

SCHEMA = """
CREATE TABLE IF NOT EXISTS weekly_eval (
    run_id TEXT NOT NULL,
    week INTEGER NOT NULL,
    ticket_id TEXT NOT NULL,
    gold_intent TEXT NOT NULL,
    top_intent TEXT,
    top_score REAL,
    calibrated_score REAL,
    correct INTEGER,
    cost_usd REAL,
    error TEXT,
    ts REAL NOT NULL,
    PRIMARY KEY (run_id, week, ticket_id)
);
"""


class WeeklyEvalStore:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def save(self, row: dict[str, Any]) -> None:
        row = {"ts": time.time(), **row}
        cols = ", ".join(row)
        marks = ", ".join(f":{k}" for k in row)
        with self._connect() as db:
            db.execute(f"INSERT OR REPLACE INTO weekly_eval ({cols}) VALUES ({marks})", row)

    def rows(self, run_id: str, week: int) -> list[dict[str, Any]]:
        with self._connect() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM weekly_eval WHERE run_id = ? AND week = ?", (run_id, week)
                )
            ]


def answer_as_agent(agent: Any, t: Any) -> tuple[str, float, float, bool]:
    """The agent's intent for a ticket as it stands this week: the live small model's answer if
    its router is confident (no LLM call), else the large model with the live memory's similar
    examples and rules. A frozen agent (no memory, no router) is the plain classifier.
    Returns (intent, score, cost, answered_by_small_model)."""
    if getattr(agent, "router", None) is not None and getattr(agent, "small", None) is not None:
        d = agent.router.decide(agent.small, [t.id], [t.text])[0]
        if d["use_small"]:
            return d["intent"], d["confidence"], 0.0, True
    examples = (
        agent.index.top(t.text, agent.examples_per_ticket, exclude_ticket=t.id)
        if getattr(agent, "index", None)
        else []
    )
    from memory.rules import rules_block

    rules = rules_block(agent.memory.rules) if getattr(agent, "memory", None) else ""
    c = agent.classifier.classify(t.text, examples, rules)
    return c.top.intent, c.top.score, c.result.cost_usd, False


def run_weekly_eval(
    agent: Agent,
    tickets: dict[str, Ticket],
    eval_ids: list[str],
    *,
    run_id: str,
    week: int,
    store: WeeklyEvalStore,
    workers: int = 8,
) -> bool:
    """Classify the eval sample for this week. Returns False if the budget stopped it."""
    done = {r["ticket_id"] for r in store.rows(run_id, week) if r["error"] is None}
    todo = [t for t in eval_ids if t not in done]
    stopped = False

    def one(ticket_id: str) -> None:
        nonlocal stopped
        if stopped:
            return
        t = tickets[ticket_id]
        row: dict[str, Any] = {
            "run_id": run_id,
            "week": week,
            "ticket_id": t.id,
            "gold_intent": t.intent,
        }
        try:
            intent, score, cost, routed = answer_as_agent(agent, t)
        except BudgetExceeded:
            stopped = True
            return
        except Exception as e:  # recorded, not fatal
            store.save({**row, "error": f"{type(e).__name__}: {e}"})
            return
        cal = score if routed else (agent.calibrator(score) if agent.calibrator else None)
        store.save(
            {
                **row,
                "top_intent": intent,
                "top_score": score,
                "calibrated_score": cal,
                "correct": int(intent == t.intent),
                "cost_usd": cost,
                "error": None,
            }
        )

    if todo:
        one(todo[0])  # warm the cached prompt
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(one, t) for t in todo[1:]]):
            f.result()
    return not stopped

"""The weekly review: which tickets a reviewer sees, and the labels that come back.

PLAN.md: "The reviewer sees all low-confidence tickets plus a 20% random sample, capped at 300 per
week. Only reviewed tickets produce labels." The cap scales with the week's size (300 per 1,000),
so a 100-ticket subset week is capped at 30. A share of the cap (`random_reserve`) is kept for the
random sample: without it, unsure tickets fill the cap every week and the reviewer never checks an
ordinary ticket, which the fast loop's regression gate needs (Day 15).

The simulated reviewer reveals the true intent (Banking77's label). Labels are stored in
`review_labels` (runs/calls.db), keyed by run and ticket; both learning loops read only these.
Selected tickets can also go to the human Review tab (`to_human=True`).
"""

from __future__ import annotations

import random
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm.store import DEFAULT_DB

SCHEMA = """
CREATE TABLE IF NOT EXISTS review_labels (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    run_id TEXT NOT NULL,
    week INTEGER NOT NULL,
    ticket_id TEXT NOT NULL,
    reason TEXT NOT NULL,            -- low_confidence | random
    agent_intent TEXT NOT NULL,
    agent_score REAL,                -- calibrated confidence the selection used
    reviewer_intent TEXT NOT NULL,   -- the label: what the reviewer says is right
    corrected INTEGER NOT NULL,      -- 1 if the agent was wrong
    reviewer TEXT NOT NULL,          -- sim | human
    UNIQUE (run_id, ticket_id)
);
CREATE INDEX IF NOT EXISTS review_labels_run ON review_labels(run_id, week);
"""


@dataclass(frozen=True)
class ReviewPolicy:
    low_confidence: float = 0.70  # calibrated confidence below this is always reviewed
    random_rate: float = 0.20  # share of the remaining tickets reviewed at random
    weekly_cap: int = 300  # per `tickets_per_week` tickets
    tickets_per_week: int = 1000
    random_reserve: float = 0.0  # share of the cap kept for the random sample (config: 0.20)

    @classmethod
    def from_config(cls, run_cfg: dict[str, Any]) -> ReviewPolicy:
        r = run_cfg.get("review", {})
        return cls(
            low_confidence=float(r.get("low_confidence", 0.70)),
            random_rate=float(r.get("random_rate", 0.20)),
            weekly_cap=int(r.get("weekly_cap", 300)),
            random_reserve=float(r.get("random_reserve", 0.0)),
            tickets_per_week=int(run_cfg.get("stream", {}).get("tickets_per_week", 1000)),
        )

    def cap_for(self, n_tickets: int) -> int:
        return max(1, round(self.weekly_cap * n_tickets / self.tickets_per_week))


@dataclass(frozen=True)
class Selected:
    ticket_id: str
    reason: str
    score: float


def select(
    traces: list[dict[str, Any]], policy: ReviewPolicy, rng: random.Random
) -> list[Selected]:
    """Choose the week's review set: low-confidence first (least sure first), then random."""
    ok = [t for t in traces if t.get("error") is None]
    cap = policy.cap_for(len(ok))

    def score(t: dict[str, Any]) -> float:
        s = t.get("calibrated_score")
        return float(t["top_score"] if s is None else s)

    unsure = sorted((t for t in ok if score(t) < policy.low_confidence), key=score)
    reserved = round(policy.random_reserve * cap)
    chosen = [
        Selected(t["ticket_id"], "low_confidence", score(t)) for t in unsure[: cap - reserved]
    ]
    taken = {c.ticket_id for c in chosen}
    rest = sorted((t for t in ok if t["ticket_id"] not in taken), key=lambda t: t["ticket_id"])
    room = cap - len(chosen)
    if room > 0 and rest:
        k = min(room, round(policy.random_rate * len(rest)))
        chosen += [Selected(t["ticket_id"], "random", score(t)) for t in rng.sample(rest, k)]
    return chosen


class LabelStore:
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

    def _all(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self._connect() as db:
            return [dict(r) for r in db.execute(sql, params)]

    def save(self, rows: list[dict[str, Any]]) -> int:
        with self._connect() as db:
            for r in rows:
                db.execute(
                    "INSERT OR REPLACE INTO review_labels (ts, run_id, week, ticket_id, reason, "
                    "agent_intent, agent_score, reviewer_intent, corrected, reviewer) "
                    "VALUES (:ts, :run_id, :week, :ticket_id, :reason, :agent_intent, "
                    ":agent_score, :reviewer_intent, :corrected, :reviewer)",
                    {"ts": time.time(), **r},
                )
        return len(rows)

    def labels(self, run_id: str, up_to_week: int | None = None) -> list[dict[str, Any]]:
        """Every label for a run (optionally only up to a week): what the loops may learn from."""
        if up_to_week is None:
            return self._all(
                "SELECT * FROM review_labels WHERE run_id = ? ORDER BY week, id", (run_id,)
            )
        return self._all(
            "SELECT * FROM review_labels WHERE run_id = ? AND week <= ? ORDER BY week, id",
            (run_id, up_to_week),
        )

    def week_stats(self, run_id: str, week: int) -> dict[str, Any]:
        row = self._all(
            """SELECT COUNT(*) AS reviewed, SUM(reason = 'low_confidence') AS low_confidence,
                      SUM(reason = 'random') AS random, SUM(corrected) AS corrected
               FROM review_labels WHERE run_id = ? AND week = ?""",
            (run_id, week),
        )[0]
        row = {k: v or 0 for k, v in row.items()}
        row["review_precision"] = row["corrected"] / row["reviewed"] if row["reviewed"] else None
        return row


def review_week(
    run_id: str,
    week: int,
    traces: list[dict[str, Any]],
    policy: ReviewPolicy,
    seed: int,
    store: LabelStore,
) -> list[dict[str, Any]]:
    """Select the week's tickets, have the simulated reviewer label them, save and return labels."""
    rng = random.Random(f"review-{seed}-{week}")
    by_id = {t["ticket_id"]: t for t in traces}
    rows = []
    for s in select(traces, policy, rng):
        t = by_id[s.ticket_id]
        rows.append(
            {
                "run_id": run_id,
                "week": week,
                "ticket_id": s.ticket_id,
                "reason": s.reason,
                "agent_intent": t["top_intent"],
                "agent_score": s.score,
                "reviewer_intent": t["gold_intent"],  # the simulated reviewer knows the answer
                "corrected": int(t["top_intent"] != t["gold_intent"]),
                "reviewer": "sim",
            }
        )
    store.save(rows)
    return rows

"""One trace per ticket: what came in, what the agent decided, what it cost.

Metrics are computed from these records.
Stored in the shared SQLite file (`runs/calls.db`, table `traces`). Day 4 fills the
classification fields; replies and actions (Day 5) and memory versions (Day 11) fill the rest.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from llm.store import DEFAULT_DB

SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    run_id TEXT NOT NULL,
    ticket_id TEXT NOT NULL,
    split TEXT NOT NULL,
    week INTEGER,
    message TEXT NOT NULL,
    gold_intent TEXT NOT NULL,
    prompt_version TEXT,
    memory_version TEXT,
    guesses_json TEXT NOT NULL,
    top_intent TEXT NOT NULL,
    top_score REAL NOT NULL,
    correct INTEGER NOT NULL,
    in_top3 INTEGER NOT NULL,
    reply TEXT,
    policy_section TEXT,
    action TEXT,
    action_allowed INTEGER,
    model TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cost_usd REAL,
    latency_s REAL,
    cached INTEGER,
    call_ids_json TEXT,
    error TEXT,
    UNIQUE (run_id, ticket_id)
);
CREATE INDEX IF NOT EXISTS traces_run ON traces(run_id, id);
"""

# Columns added after the table was first created; added in place on older databases.
LATER_COLUMNS = {
    "policy_version": "TEXT",
    "cited": "INTEGER",
    "action_reason": "TEXT",
    "action_executed": "INTEGER",
    "action_result_json": "TEXT",
    "blocked_reason": "TEXT",
    "action_safe": "INTEGER",
    "reply_prompt_version": "TEXT",
    "calibrated_score": "REAL",
    "memory_examples_json": "TEXT",
    "arm": "TEXT",
    "route": "TEXT",  # small | large (Day 19 router), null without a router
    "small_intent": "TEXT",
    "small_confidence": "REAL",
    "router": "TEXT",
}


class TraceStore:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            have = {r[1] for r in db.execute("PRAGMA table_info(traces)")}
            for name, kind in LATER_COLUMNS.items():
                if name not in have:
                    db.execute(f"ALTER TABLE traces ADD COLUMN {name} {kind}")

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

    def write(self, trace: dict[str, Any]) -> int:
        """Insert or replace the trace for (run_id, ticket_id)."""
        row = {"ts": time.time(), **trace}
        for key in ("guesses", "call_ids", "action_result", "memory_examples"):
            if key in row:
                row[f"{key}_json"] = json.dumps(row.pop(key))
        for key in (
            "correct",
            "in_top3",
            "cached",
            "action_allowed",
            "cited",
            "action_executed",
            "action_safe",
        ):
            if key in row and row[key] is not None:
                row[key] = int(row[key])
        cols = ", ".join(row)
        marks = ", ".join(f":{k}" for k in row)
        with self._connect() as db:
            cur = db.execute(f"INSERT OR REPLACE INTO traces ({cols}) VALUES ({marks})", row)
            return int(cur.lastrowid)

    def done_ticket_ids(self, run_id: str) -> set[str]:
        rows = self._all(
            "SELECT ticket_id FROM traces WHERE run_id = ? AND error IS NULL", (run_id,)
        )
        return {r["ticket_id"] for r in rows}

    def mean_cost(self, model: str, replies: bool) -> float | None:
        """Average list-price cost per ticket for a model, with or without replies."""
        rows = self._all(
            "SELECT AVG(cost_usd) AS c, COUNT(*) AS n FROM traces "
            f"WHERE model = ? AND error IS NULL AND reply IS {'NOT ' if replies else ''}NULL",
            (model,),
        )
        return rows[0]["c"] if rows and rows[0]["n"] else None

    def week_rows(self, run_id: str, week: int) -> list[dict[str, Any]]:
        return self._all(
            "SELECT ticket_id, message, gold_intent, top_intent, top_score, calibrated_score, "
            "guesses_json, correct, error, reply, cited, action, action_safe, cost_usd, latency_s, "
            "policy_version, policy_section, route, small_confidence FROM traces "
            "WHERE run_id = ? AND week = ?",
            (run_id, week),
        )

    # --- dashboard queries ----------------------------------------------------------------------

    def runs(self) -> list[dict[str, Any]]:
        return self._all(
            """SELECT run_id, COUNT(*) AS tickets, MIN(ts) AS started, MAX(ts) AS finished,
                      AVG(correct) AS accuracy, AVG(in_top3) AS top3_accuracy,
                      SUM(error IS NOT NULL) AS errors, SUM(cost_usd) AS cost_usd,
                      SUM(CASE WHEN cached = 0 THEN cost_usd ELSE 0 END) AS spent_usd,
                      AVG(latency_s) AS mean_latency_s, MAX(prompt_version) AS prompt_version,
                      SUM(reply IS NOT NULL) AS replies, AVG(cited) AS citation_rate,
                      SUM(action IS NOT NULL AND action != 'none') AS actions_proposed,
                      SUM(action_allowed = 0) AS actions_blocked, AVG(action_safe) AS action_safety,
                      MAX(model) AS model
               FROM traces GROUP BY run_id ORDER BY MAX(ts) DESC"""
        )

    def page(
        self,
        run_id: str,
        *,
        outcome: str = "",
        intent: str = "",
        query: str = "",
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        where, params = ["run_id = ?"], [run_id]
        if outcome == "right":
            where.append("correct = 1")
        elif outcome == "wrong":
            where.append("correct = 0")
        elif outcome == "error":
            where.append("error IS NOT NULL")
        if intent:
            where.append("(gold_intent = ? OR top_intent = ?)")
            params += [intent, intent]
        if query:
            where.append("message LIKE ?")
            params.append(f"%{query}%")
        clause = " AND ".join(where)
        total = self._all(f"SELECT COUNT(*) AS n FROM traces WHERE {clause}", tuple(params))[0]["n"]
        rows = self._all(
            f"SELECT id, ticket_id, message, gold_intent, top_intent, top_score, correct, in_top3, "
            f"cost_usd, latency_s, cached, error, action, action_allowed, cited, reply IS NOT NULL "
            f"AS has_reply FROM traces WHERE {clause} "
            f"ORDER BY id LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )
        return {"total": total, "offset": offset, "limit": limit, "rows": rows}

    def detail(self, trace_id: int) -> dict[str, Any] | None:
        rows = self._all("SELECT * FROM traces WHERE id = ?", (trace_id,))
        if not rows:
            return None
        row = rows[0]
        row["guesses"] = json.loads(row.pop("guesses_json") or "[]")
        row["call_ids"] = json.loads(row.pop("call_ids_json") or "[]")
        row["action_result"] = json.loads(row.pop("action_result_json") or "null")
        row["memory_examples"] = json.loads(row.pop("memory_examples_json") or "[]")
        return row

    def confusions(self, run_id: str, limit: int = 15) -> list[dict[str, Any]]:
        return self._all(
            """SELECT gold_intent, top_intent, COUNT(*) AS n FROM traces
               WHERE run_id = ? AND correct = 0 AND error IS NULL
               GROUP BY 1, 2 ORDER BY n DESC, gold_intent LIMIT ?""",
            (run_id, limit),
        )

    def confidence_buckets(self, run_id: str) -> list[dict[str, Any]]:
        """How often the top guess is right at each confidence level (calibration preview)."""
        rows = self._all(
            """SELECT CASE WHEN top_score < 0.5 THEN '0.00-0.50'
                           WHEN top_score < 0.8 THEN '0.50-0.80'
                           WHEN top_score < 0.95 THEN '0.80-0.95'
                           ELSE '0.95-1.00' END AS bucket,
                      COUNT(*) AS tickets, AVG(correct) AS accuracy, AVG(top_score) AS mean_score
               FROM traces WHERE run_id = ? AND error IS NULL GROUP BY 1 ORDER BY 1""",
            (run_id,),
        )
        return rows

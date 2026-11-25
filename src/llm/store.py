"""SQLite record of every model call: what was asked, what came back, tokens, cost, latency.

One file (default `runs/calls.db`) shared by all runs; each row carries its `run_id`. Standard
library only. WAL mode lets the dashboard read while a run is writing.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llm.client import LLMResult

DEFAULT_DB = Path("runs/calls.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    run_id TEXT NOT NULL,
    role TEXT,
    model TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    stop_reason TEXT,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cache_creation_input_tokens INTEGER NOT NULL,
    cache_read_input_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    latency_s REAL NOT NULL,
    cached INTEGER NOT NULL,
    request_hash TEXT NOT NULL,
    prompt_preview TEXT,
    reply_preview TEXT,
    request_json TEXT,
    response_json TEXT
);
CREATE INDEX IF NOT EXISTS calls_run ON calls(run_id);
CREATE INDEX IF NOT EXISTS calls_ts ON calls(ts);
-- covering indexes for the dashboard's cost summaries: they never read the large JSON columns
CREATE INDEX IF NOT EXISTS calls_cost ON calls(cached, input_tokens, output_tokens, cost_usd);
CREATE INDEX IF NOT EXISTS calls_latency ON calls(cached, latency_s);
CREATE INDEX IF NOT EXISTS calls_by_run
    ON calls(run_id, cached, input_tokens, output_tokens, cost_usd);
CREATE INDEX IF NOT EXISTS calls_by_model
    ON calls(model, cached, input_tokens, output_tokens, cost_usd);
CREATE INDEX IF NOT EXISTS calls_by_role
    ON calls(role, cached, input_tokens, output_tokens, cost_usd);
CREATE INDEX IF NOT EXISTS calls_timeline ON calls(cached, ts, run_id, cost_usd);
"""

SUMMARY_COLUMNS = """
    COUNT(*) AS calls,
    SUM(cached = 0) AS api_calls,
    SUM(cached = 1) AS cache_hits,
    COALESCE(SUM(input_tokens), 0) AS input_tokens,
    COALESCE(SUM(output_tokens), 0) AS output_tokens,
    COALESCE(SUM(cost_usd), 0) AS cost_usd,
    COALESCE(SUM(CASE WHEN cached = 0 THEN cost_usd ELSE 0 END), 0) AS spent_usd
"""

LIST_COLUMNS = (
    "id, ts, run_id, role, model, stop_reason, input_tokens, output_tokens, cost_usd, "
    "latency_s, cached, prompt_preview, reply_preview"
)


class CallStore:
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
            with db:  # commits on success
                yield db
        finally:
            db.close()

    def record(self, result: LLMResult, *, run_id: str, role: str | None) -> int:
        f = result.trace_fields()
        row = {
            "ts": time.time(),
            "run_id": run_id,
            "role": role,
            **{k: f[k] for k in f if k != "request_hash"},
            "cached": int(result.cached),
            "request_hash": result.request_hash,
            "request_json": json.dumps(result.request),
            "response_json": json.dumps(result.response),
        }
        return self.insert(row)

    def insert(self, row: dict[str, Any]) -> int:
        cols = ", ".join(row)
        marks = ", ".join(f":{k}" for k in row)
        with self._connect() as db:
            cur = db.execute(f"INSERT INTO calls ({cols}) VALUES ({marks})", row)
            return int(cur.lastrowid)

    # --- queries for the dashboard -------------------------------------------------------------

    def _all(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self._connect() as db:
            return [dict(r) for r in db.execute(sql, params)]

    @staticmethod
    def empty_totals() -> dict[str, Any]:
        keys = ("calls", "api_calls", "cache_hits", "input_tokens", "output_tokens")
        return {
            **dict.fromkeys(keys, 0),
            "cost_usd": 0.0,
            "spent_usd": 0.0,
            "cache_hit_rate": 0.0,
            "p50_latency_s": None,
            "p90_latency_s": None,
        }

    def totals(self) -> dict[str, Any]:
        row = self._all(f"SELECT {SUMMARY_COLUMNS} FROM calls")[0]
        row = {k: (v or 0) for k, v in row.items()}
        row["cache_hit_rate"] = row["cache_hits"] / row["calls"] if row["calls"] else 0.0
        lat = [
            r["latency_s"]
            for r in self._all("SELECT latency_s FROM calls WHERE cached = 0 ORDER BY latency_s")
        ]
        row["p50_latency_s"] = _percentile(lat, 0.50)
        row["p90_latency_s"] = _percentile(lat, 0.90)
        return row

    def group_by(self, column: str) -> list[dict[str, Any]]:
        if column not in {"run_id", "model", "role"}:
            raise ValueError(column)
        rows = self._all(
            f"SELECT COALESCE({column}, '-') AS {column}, {SUMMARY_COLUMNS} "
            f"FROM calls GROUP BY 1 ORDER BY spent_usd DESC"
        )
        for r in rows:
            r["cache_hit_rate"] = r["cache_hits"] / r["calls"] if r["calls"] else 0.0
        return rows

    def timeline(self, bucket_s: int = 600) -> list[dict[str, Any]]:
        """Cumulative money spent, one point per `bucket_s` seconds that had API calls (cache hits
        spend nothing). Bucketed in SQL so a project with ~100k calls stays a few hundred points."""
        points, total = [], 0.0
        for r in self._all(
            "SELECT MAX(ts) AS ts, MAX(run_id) AS run_id, SUM(cost_usd) AS cost FROM calls "
            "WHERE cached = 0 GROUP BY CAST(ts / ? AS INTEGER) ORDER BY 1",
            (bucket_s,),
        ):
            total += r["cost"] or 0.0
            points.append({"ts": r["ts"], "run_id": r["run_id"], "spent_usd": total})
        return points

    def recent(self, limit: int = 50, run_id: str | None = None) -> list[dict[str, Any]]:
        where, params = ("WHERE run_id = ?", (run_id,)) if run_id else ("", ())
        return self._all(
            f"SELECT {LIST_COLUMNS} FROM calls {where} ORDER BY ts DESC, id DESC LIMIT ?",
            (*params, limit),
        )

    def search(
        self, *, query: str = "", run_id: str = "", offset: int = 0, limit: int = 50
    ) -> dict[str, Any]:
        """A page of calls, newest first, filtered by run and by text in the question or answer."""
        where, params = [], []
        if run_id:
            where.append("run_id = ?")
            params.append(run_id)
        if query:
            where.append("(prompt_preview LIKE ? OR reply_preview LIKE ? OR request_json LIKE ?)")
            params += [f"%{query}%"] * 3
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        total = self._all(f"SELECT COUNT(*) AS n FROM calls {clause}", tuple(params))[0]["n"]
        rows = self._all(
            f"SELECT {LIST_COLUMNS} FROM calls {clause} ORDER BY ts DESC, id DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )
        return {"total": total, "offset": offset, "limit": limit, "rows": rows}

    def run_ids(self) -> list[str]:
        return [r["run_id"] for r in self._all("SELECT DISTINCT run_id FROM calls ORDER BY 1")]

    def detail(self, call_id: int) -> dict[str, Any] | None:
        rows = self._all("SELECT * FROM calls WHERE id = ?", (call_id,))
        if not rows:
            return None
        row = rows[0]
        for key in ("request_json", "response_json"):
            row[key.removesuffix("_json")] = json.loads(row.pop(key) or "null")
        return row


def _percentile(sorted_values: list[float], q: float) -> float | None:
    if not sorted_values:
        return None
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]

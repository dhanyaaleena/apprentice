"""The record of trained small models in runs/calls.db (`small_models`), for reports and the UI."""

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
CREATE TABLE IF NOT EXISTS small_models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    run_id TEXT NOT NULL,          -- the run whose training set it learned from
    week INTEGER NOT NULL,
    variant TEXT NOT NULL,         -- training-set variant: full | reviewer_only
    kind TEXT NOT NULL,            -- baseline | finetune
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    train_set_sha256 TEXT NOT NULL,
    training_json TEXT NOT NULL,   -- rows, classes, seconds, settings
    metrics_json TEXT NOT NULL,    -- on the weekly eval sample
    UNIQUE (run_id, week, variant, kind)
);
"""


class ModelRegistry:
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

    def save(self, **row: Any) -> None:
        row = {
            **row,
            "training_json": json.dumps(row.pop("training")),
            "metrics_json": json.dumps(row.pop("metrics")),
        }
        with self._connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO small_models (ts, run_id, week, variant, kind, path, "
                "sha256, train_set_sha256, training_json, metrics_json) VALUES (:ts, :run_id, "
                ":week, :variant, :kind, :path, :sha256, :train_set_sha256, :training_json, "
                ":metrics_json)",
                {"ts": time.time(), **row},
            )

    def get(self, run_id: str, week: int, variant: str, kind: str) -> dict[str, Any] | None:
        rows = self.models(run_id)
        return next(
            (r for r in rows if (r["week"], r["variant"], r["kind"]) == (week, variant, kind)), None
        )

    def models(self, run_id: str | None = None) -> list[dict[str, Any]]:
        sql, args = "SELECT * FROM small_models", ()
        if run_id:
            sql, args = sql + " WHERE run_id = ?", (run_id,)
        with self._connect() as db:
            out = [dict(r) for r in db.execute(sql + " ORDER BY kind, variant, week", args)]
        for r in out:
            r["training"] = json.loads(r.pop("training_json"))
            r["metrics"] = json.loads(r.pop("metrics_json"))
        return out

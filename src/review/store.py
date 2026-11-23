"""The human review queue: tickets waiting for a person to check, and what that person decided.

Lives in the same SQLite file as the call store (`runs/calls.db`). Two kinds of item:

- practice: a customer message with no agent answer. The reviewer labels the intent; afterwards the
  dataset's own label is shown, so the reviewer learns the 77 intents (available now).
- agent: the agent's answer to a ticket (top-3 intents with confidence, reply, action). The reviewer
  approves it or corrects it (from Day 4 on, when the agent exists).

The dataset label (`gold_intent`) is stored for scoring but never sent to the page before the
reviewer has decided, so it can't bias the review.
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
CREATE TABLE IF NOT EXISTS review_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_ts REAL NOT NULL,
    run_id TEXT NOT NULL,
    ticket_id TEXT NOT NULL,
    source TEXT NOT NULL,              -- practice | agent
    selected_reason TEXT NOT NULL,     -- practice | low_confidence | random
    message TEXT NOT NULL,
    gold_intent TEXT NOT NULL,
    agent_intent TEXT,
    agent_confidence REAL,
    agent_top3_json TEXT,              -- [{"intent": ..., "score": ...}, ...]
    agent_reply TEXT,
    agent_action TEXT,
    status TEXT NOT NULL DEFAULT 'pending',   -- pending | done | skipped
    reviewed_ts REAL,
    verdict TEXT,                      -- approved | corrected | labelled
    reviewer_intent TEXT,              -- the intent the reviewer says is right
    reply_ok INTEGER,                  -- 1 good, 0 wrong, NULL not judged
    note TEXT,
    reviewer TEXT,
    UNIQUE (run_id, ticket_id)
);
CREATE INDEX IF NOT EXISTS review_status ON review_items(status, created_ts);
"""

# Columns added after the table was first created; added in place on older databases.
LATER_COLUMNS = {"policy_section": "TEXT", "policy_version": "TEXT"}

PUBLIC_COLUMNS = (
    "id, created_ts, run_id, ticket_id, source, selected_reason, message, agent_intent, "
    "agent_confidence, agent_top3_json, agent_reply, agent_action, status, policy_section, "
    "policy_version"
)


class ReviewStore:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            have = {r[1] for r in db.execute("PRAGMA table_info(review_items)")}
            for name, kind in LATER_COLUMNS.items():
                if name not in have:
                    db.execute(f"ALTER TABLE review_items ADD COLUMN {name} {kind}")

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

    # --- filling the queue ----------------------------------------------------------------------

    def enqueue(
        self,
        *,
        run_id: str,
        ticket_id: str,
        message: str,
        gold_intent: str,
        source: str = "agent",
        selected_reason: str = "random",
        agent_intent: str | None = None,
        agent_confidence: float | None = None,
        agent_top3: list[dict[str, Any]] | None = None,
        agent_reply: str | None = None,
        agent_action: str | None = None,
        policy_section: str | None = None,
        policy_version: str | None = None,
    ) -> int | None:
        """Add a ticket to the queue. Returns its id, or None if it was already queued."""
        if source not in {"practice", "agent"}:
            raise ValueError(f"unknown source {source!r}")
        with self._connect() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO review_items (created_ts, run_id, ticket_id, source, "
                "selected_reason, message, gold_intent, agent_intent, agent_confidence, "
                "agent_top3_json, agent_reply, agent_action, policy_section, policy_version) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    time.time(),
                    run_id,
                    ticket_id,
                    source,
                    selected_reason,
                    message,
                    gold_intent,
                    agent_intent,
                    agent_confidence,
                    json.dumps(agent_top3) if agent_top3 is not None else None,
                    agent_reply,
                    agent_action,
                    policy_section,
                    policy_version,
                ),
            )
            return int(cur.lastrowid) if cur.rowcount else None

    def backfill_policy(self, lookup: dict[tuple[str, str], tuple[str, str]]) -> int:
        """Fill policy section/version on older agent items from {(run, ticket): (sec, ver)}."""
        missing = self._all(
            "SELECT id, run_id, ticket_id FROM review_items "
            "WHERE source = 'agent' AND policy_section IS NULL"
        )
        n = 0
        with self._connect() as db:
            for m in missing:
                hit = lookup.get((m["run_id"], m["ticket_id"]))
                if hit:
                    db.execute(
                        "UPDATE review_items SET policy_section = ?, policy_version = ? "
                        "WHERE id = ?",
                        (hit[0], hit[1], m["id"]),
                    )
                    n += 1
        return n

    def queued_ticket_ids(self, run_id: str) -> set[str]:
        rows = self._all("SELECT ticket_id FROM review_items WHERE run_id = ?", (run_id,))
        return {r["ticket_id"] for r in rows}

    # --- reviewing ------------------------------------------------------------------------------

    def next_pending(self) -> dict[str, Any] | None:
        """The next item to review (agent tickets before practice), without the dataset label."""
        rows = self._all(
            f"SELECT {PUBLIC_COLUMNS} FROM review_items WHERE status = 'pending' "
            "ORDER BY source = 'agent' DESC, created_ts, id LIMIT 1"
        )
        return _public(rows[0]) if rows else None

    def submit(
        self,
        item_id: int,
        *,
        reviewer_intent: str,
        reply_ok: bool | None = None,
        note: str = "",
        reviewer: str = "human",
    ) -> dict[str, Any]:
        """Record a decision, or change an earlier one. Returns the item with the dataset label."""
        item = self._get(item_id)
        if item is None:
            raise KeyError(item_id)
        if item["source"] == "practice":
            verdict = "labelled"
        else:
            verdict = "approved" if reviewer_intent == item["agent_intent"] else "corrected"
        with self._connect() as db:
            db.execute(
                "UPDATE review_items SET status='done', reviewed_ts=?, verdict=?, "
                "reviewer_intent=?, reply_ok=?, note=?, reviewer=? WHERE id=?",
                (
                    time.time(),
                    verdict,
                    reviewer_intent,
                    None if reply_ok is None else int(reply_ok),
                    note.strip() or None,
                    reviewer,
                    item_id,
                ),
            )
        return self._decided(item_id)

    def skip(self, item_id: int) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE review_items SET status='skipped', reviewed_ts=? "
                "WHERE id=? AND status='pending'",
                (time.time(), item_id),
            )

    # --- reading back ---------------------------------------------------------------------------

    def _get(self, item_id: int) -> dict[str, Any] | None:
        rows = self._all("SELECT * FROM review_items WHERE id = ?", (item_id,))
        return rows[0] if rows else None

    def item(self, item_id: int) -> dict[str, Any] | None:
        """One item for the dashboard: with your decision and the dataset label once decided,
        without the label while it's still pending."""
        row = self._get(item_id)
        if row is None:
            return None
        return self._decided(item_id) if row["status"] == "done" else _public(row)

    def _decided(self, item_id: int) -> dict[str, Any]:
        item = self._get(item_id)
        assert item is not None
        out = _public(item)
        for k in ("gold_intent", "verdict", "reviewer_intent", "reply_ok", "note", "reviewed_ts"):
            out[k] = item[k]
        out["agrees_with_dataset"] = item["reviewer_intent"] == item["gold_intent"]
        if item["agent_intent"] is not None:
            out["agent_was_right"] = item["agent_intent"] == item["gold_intent"]
        return out

    def history(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        rows = self._all(
            "SELECT id FROM review_items WHERE status = 'done' "
            "ORDER BY reviewed_ts DESC, id DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
        return [self._decided(r["id"]) for r in rows]

    def stats(self) -> dict[str, Any]:
        row = self._all(
            """SELECT
                SUM(status = 'pending') AS pending,
                SUM(status = 'done') AS reviewed,
                SUM(status = 'skipped') AS skipped,
                SUM(status = 'done' AND reviewer_intent = gold_intent) AS agree,
                SUM(status = 'done' AND verdict = 'approved') AS approved,
                SUM(status = 'done' AND verdict = 'corrected') AS corrected,
                SUM(status = 'done' AND verdict = 'labelled') AS labelled,
                SUM(status = 'pending' AND source = 'practice') AS pending_practice,
                SUM(status = 'pending' AND source = 'agent') AS pending_agent
            FROM review_items"""
        )[0]
        row = {k: v or 0 for k, v in row.items()}
        row["agreement_rate"] = row["agree"] / row["reviewed"] if row["reviewed"] else None
        confusions = self._all(
            """SELECT reviewer_intent, gold_intent, COUNT(*) AS n FROM review_items
               WHERE status = 'done' AND reviewer_intent != gold_intent
               GROUP BY 1, 2 ORDER BY n DESC LIMIT 10"""
        )
        row["top_disagreements"] = confusions
        return row


def _public(row: dict[str, Any]) -> dict[str, Any]:
    out = {k: row[k] for k in PUBLIC_COLUMNS.split(", ")}
    top3 = out.pop("agent_top3_json")
    out["agent_top3"] = json.loads(top3) if top3 else None
    return out

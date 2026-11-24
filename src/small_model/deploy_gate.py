"""The slow loop's deploy gate and model cards (PLAN.md Core 2, "Deploy gate"; Day 20).

"A new small model goes live only if, on the weekly eval sample, the whole system is at least as
accurate and no more expensive than the current one, and no single intent drops by more than 10
points. That last check catches rare intents collapsing, which an overall average hides. Each
version gets a short model card: data counts, metrics, threshold, coverage."

"The whole system" is the router + small model where the router lets it answer, and the large
model (Haiku's recorded answers) for the rest. "None" (no small model live) means Haiku answers
everything. Per-intent drops are only judged for intents with at least `min_tickets` eval
tickets: with ~13 per intent, one ticket moves an intent by 7-8 points.

The live small model is a pointer file (runs/<run>/small_models/LIVE) with a pointer log; the
pointer moves only when the gate accepts. Decisions go to the `deploy_gate` table; each
candidate's model card is written once to runs/<run>/small_models/cards/.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from llm.store import DEFAULT_DB

NONE = "none"  # no small model live: the large model answers every ticket


@dataclass
class SystemScore:
    """How the whole system does on the eval sample with one small model (or none)."""

    name: str
    tickets: int
    accuracy: float
    cost_per_1000: float
    coverage: float  # share of tickets the small model answered
    per_intent: dict[str, list[float]] = field(default_factory=dict)  # intent -> [n, accuracy]


def score_system(
    name: str,
    gold: Sequence[str],
    large_intent: Sequence[str],
    use_small: Sequence[bool] | None,
    small_intent: Sequence[str] | None,
    *,
    classify_cost: float,
    reply_cost: float,
) -> SystemScore:
    """`use_small`/`small_intent` None: no small model, the large model answers everything."""
    n = len(gold)
    use = list(use_small) if use_small is not None else [False] * n
    answer = [
        s if u else g
        for u, s, g in zip(use, small_intent or large_intent, large_intent, strict=True)
    ]
    right = [a == t for a, t in zip(answer, gold, strict=True)]
    by: dict[str, list[bool]] = defaultdict(list)
    for t, ok in zip(gold, right, strict=True):
        by[t].append(ok)
    cover = sum(use) / n if n else 0.0
    return SystemScore(
        name=name,
        tickets=n,
        accuracy=sum(right) / n if n else 0.0,
        cost_per_1000=1000 * (classify_cost * (1 - cover) + reply_cost),
        coverage=cover,
        per_intent={k: [len(v), sum(v) / len(v)] for k, v in sorted(by.items())},
    )


@dataclass
class GatePolicy:
    per_intent_max_drop: float = 0.10
    min_tickets: int = 10  # only judge intents with at least this many eval tickets
    accuracy_tolerance: float = 1e-9
    cost_tolerance: float = 1e-9

    @classmethod
    def from_config(cls, slow_loop: dict[str, Any]) -> GatePolicy:
        return cls(
            per_intent_max_drop=float(slow_loop.get("per_intent_max_drop", 0.10)),
            min_tickets=int(slow_loop.get("per_intent_min_tickets", 10)),
        )


@dataclass
class GateDecision:
    candidate: str
    current: str
    accepted: bool
    reason: str
    candidate_score: dict[str, Any]
    current_score: dict[str, Any]
    intent_drops: list[dict[str, Any]]  # every judged intent that fell, worst first
    ts: float = field(default_factory=time.time)


def decide(candidate: SystemScore, current: SystemScore, policy: GatePolicy) -> GateDecision:
    problems = []
    if candidate.accuracy < current.accuracy - policy.accuracy_tolerance:
        problems.append(
            f"less accurate: {100 * candidate.accuracy:.1f}% vs {100 * current.accuracy:.1f}%"
        )
    if candidate.cost_per_1000 > current.cost_per_1000 + policy.cost_tolerance:
        problems.append(
            f"more expensive: ${candidate.cost_per_1000:.3f} vs "
            f"${current.cost_per_1000:.3f} per 1,000"
        )
    drops = []
    for intent, (n, acc) in candidate.per_intent.items():
        cur = current.per_intent.get(intent)
        if cur is None or n < policy.min_tickets:
            continue
        if acc < cur[1]:
            drops.append(
                {
                    "intent": intent,
                    "tickets": int(n),
                    "current": cur[1],
                    "candidate": acc,
                    "drop": cur[1] - acc,
                }
            )
    drops.sort(key=lambda d: -d["drop"])
    too_far = [d for d in drops if d["drop"] > policy.per_intent_max_drop + 1e-9]
    if too_far:
        worst = too_far[0]
        problems.append(
            f"{len(too_far)} intent(s) fell more than {100 * policy.per_intent_max_drop:.0f} "
            f"points, worst {worst['intent']} {100 * worst['current']:.0f}% -> "
            f"{100 * worst['candidate']:.0f}%"
        )
    reason = (
        "; ".join(problems)
        if problems
        else (
            f"accuracy {100 * current.accuracy:.1f}% -> {100 * candidate.accuracy:.1f}%, "
            f"${current.cost_per_1000:.3f} -> ${candidate.cost_per_1000:.3f} per 1,000, "
            f"no intent fell more than {100 * policy.per_intent_max_drop:.0f} points"
        )
    )
    return GateDecision(
        candidate.name,
        current.name,
        not problems,
        reason,
        _brief(candidate),
        _brief(current),
        drops[:20],
    )


def _brief(s: SystemScore) -> dict[str, Any]:
    return {
        "accuracy": s.accuracy,
        "cost_per_1000": s.cost_per_1000,
        "coverage": s.coverage,
        "tickets": s.tickets,
    }


# --- the live pointer -------------------------------------------------------------------------


class LivePointer:
    """runs/<run>/small_models/LIVE names the live small model; every move is logged."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.path = folder / "LIVE"
        self.log = folder / "live_log.jsonl"

    def get(self) -> str:
        return self.path.read_text().strip() if self.path.exists() else NONE

    def set(self, name: str, reason: str) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        before = self.get()
        self.path.write_text(name + "\n")
        with self.log.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps({"ts": time.time(), "from": before, "to": name, "reason": reason}) + "\n"
            )

    def history(self) -> list[dict[str, Any]]:
        if not self.log.exists():
            return []
        return [json.loads(x) for x in self.log.read_text().splitlines() if x.strip()]


# --- records ----------------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS deploy_gate (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    run_id TEXT NOT NULL,
    week INTEGER NOT NULL,
    candidate TEXT NOT NULL,
    current TEXT NOT NULL,
    accepted INTEGER NOT NULL,
    reason TEXT NOT NULL,
    decision_json TEXT NOT NULL,
    card_path TEXT
);
"""


class GateLog:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        with self._connect() as db:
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

    def save(self, run_id: str, week: int, d: GateDecision, card_path: str | None) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO deploy_gate (ts, run_id, week, candidate, current, accepted, reason, "
                "decision_json, card_path) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    d.ts,
                    run_id,
                    week,
                    d.candidate,
                    d.current,
                    int(d.accepted),
                    d.reason,
                    json.dumps(asdict(d)),
                    card_path,
                ),
            )

    def rows(self, run_id: str | None = None) -> list[dict[str, Any]]:
        sql, args = "SELECT * FROM deploy_gate", ()
        if run_id:
            sql, args = sql + " WHERE run_id = ?", (run_id,)
        with self._connect() as db:
            out = [dict(r) for r in db.execute(sql + " ORDER BY id", args)]
        for r in out:
            r["decision"] = json.loads(r.pop("decision_json"))
            r["accepted"] = bool(r["accepted"])
        return out


def write_card(path: Path, card: dict[str, Any]) -> None:
    """A model card is written once."""
    if path.exists():
        raise FileExistsError(f"{path} exists; a model card is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(card, indent=1))

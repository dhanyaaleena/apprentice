"""Answer quality: an LLM judge grades sampled replies against the policy in force that week.

PLAN.md: "LLM judge on 100 sampled replies per week: does the reply follow the current policy
version and cite it? Validate the judge on 50 hand-checked replies first."

The judge (the `judge` role, a different model from the agent) sees the customer's message, the
policy section for what they actually asked (their true intent) in the version in force that
week, and the agent's reply. Citation of the right section is checked in code, not by the judge.

    make judge                      # grade the newest simulation run's sample
    make judge-agreement            # judge vs your hand grades (Review tab -> Grade replies)
"""

from __future__ import annotations

import json
import random
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm.client import LLMClient
from llm.store import DEFAULT_DB
from policy.store import Policies

PROMPT_VERSION = "judge-v1"

INSTRUCTIONS = """\
You grade replies written by a support agent for Larkspur Bank. You are strict and literal.

You get the customer's message, the bank's policy section for what the customer actually asked \
about (the version in force when they wrote), and the agent's reply. Decide:

1. answers_question: does the reply address what the customer is actually asking? A reply about \
a different topic, or one that dodges the question, does not.
2. follows_policy: is every fact in the reply (fees, limits, timings, steps, eligibility) \
consistent with the policy section? Invented details, or numbers that differ from the policy, \
mean false. Saying less than the policy is fine; saying something different is not.
3. uses_outdated_policy: does the reply state a fee, limit or timing that contradicts the policy \
section, as an older version of the policy would?

verdict is "pass" only if answers_question and follows_policy are both true. Give a one-sentence \
reason naming the specific problem, or what makes it good."""

SCHEMA = {
    "type": "object",
    "properties": {
        "answers_question": {"type": "boolean"},
        "follows_policy": {"type": "boolean"},
        "uses_outdated_policy": {"type": "boolean"},
        "verdict": {"type": "string", "enum": ["pass", "fail"]},
        "reason": {"type": "string"},
    },
    "required": ["answers_question", "follows_policy", "uses_outdated_policy", "verdict", "reason"],
    "additionalProperties": False,
}

TABLE = """
CREATE TABLE IF NOT EXISTS reply_grades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    run_id TEXT NOT NULL,
    ticket_id TEXT NOT NULL,
    week INTEGER,
    policy_version TEXT,
    grader TEXT NOT NULL,              -- judge | human
    verdict TEXT NOT NULL,             -- pass | fail
    answers_question INTEGER,
    follows_policy INTEGER,
    uses_outdated_policy INTEGER,
    cites_correct_section INTEGER,
    reason TEXT,
    model TEXT,
    cost_usd REAL,
    call_id INTEGER,
    UNIQUE (run_id, ticket_id, grader)
);
"""


@dataclass(frozen=True)
class Grade:
    verdict: str
    answers_question: bool
    follows_policy: bool
    uses_outdated_policy: bool
    reason: str


class GradeStore:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(TABLE)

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

    def save(self, row: dict[str, Any]) -> None:
        row = {"ts": time.time(), **row}
        for k in (
            "answers_question",
            "follows_policy",
            "uses_outdated_policy",
            "cites_correct_section",
        ):
            if row.get(k) is not None:
                row[k] = int(row[k])
        cols = ", ".join(row)
        marks = ", ".join(f":{k}" for k in row)
        with self._connect() as db:
            db.execute(f"INSERT OR REPLACE INTO reply_grades ({cols}) VALUES ({marks})", row)

    def grades(self, run_id: str | None = None, grader: str | None = None) -> list[dict[str, Any]]:
        where, params = [], []
        if run_id:
            where.append("run_id = ?")
            params.append(run_id)
        if grader:
            where.append("grader = ?")
            params.append(grader)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        return self._all(f"SELECT * FROM reply_grades {clause} ORDER BY week, id", tuple(params))

    def graded_ids(self, run_id: str, grader: str) -> set[str]:
        return {g["ticket_id"] for g in self.grades(run_id, grader)}


class Judge:
    def __init__(self, client: LLMClient, policies: Policies, *, effort: str = "low"):
        self.client = client
        self.policies = policies
        self.effort = effort

    def grade(self, message: str, true_intent: str, version: str, reply: str) -> tuple[Grade, Any]:
        section = self.policies.section(true_intent, version)
        content = (
            f"Customer message:\n{message}\n\n"
            f"Policy section {section.citation()} {section.heading} (in force now):\n"
            f"{section.text}\n\n"
            f"Agent's reply:\n{reply}"
        )
        result = self.client.complete(
            [{"role": "user", "content": content}],
            role="judge",
            system=[{"type": "text", "text": INSTRUCTIONS, "cache_control": {"type": "ephemeral"}}],
            max_tokens=4096,
            effort=self.effort,
            output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
        )
        if result.stop_reason in ("refusal", "max_tokens"):
            raise RuntimeError(f"judge stopped with {result.stop_reason}")
        d = json.loads(result.text)
        grade = Grade(
            d["verdict"],
            d["answers_question"],
            d["follows_policy"],
            d["uses_outdated_policy"],
            d["reason"].strip(),
        )
        return grade, result


def sample_for_judging(
    rows: list[dict[str, Any]], per_week: int, seed: int = 0
) -> list[dict[str, Any]]:
    """A fixed sample of replied tickets per week (the same every time for a run)."""
    by_week: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        if r.get("reply") and r.get("error") is None and r.get("week") is not None:
            by_week.setdefault(r["week"], []).append(r)
    out = []
    for week, items in sorted(by_week.items()):
        items = sorted(items, key=lambda r: r["ticket_id"])
        k = min(per_week, len(items))
        out += random.Random(f"judge-{seed}-{week}").sample(items, k)
    return out


def cites_correct_section(policies: Policies, true_intent: str, reply: str) -> bool:
    return policies.section(true_intent, "v1").citation() in reply


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Agreement between two graders beyond what chance would give (1 = perfect, 0 = chance)."""
    n = len(a)
    if n == 0:
        return None
    labels = sorted(set(a) | set(b))
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    expected = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def agreement(store: GradeStore, run_id: str | None = None) -> dict[str, Any]:
    """Judge vs human on the tickets both graded."""
    judge = {(g["run_id"], g["ticket_id"]): g for g in store.grades(run_id, "judge")}
    pairs = [
        (judge[(h["run_id"], h["ticket_id"])], h)
        for h in store.grades(run_id, "human")
        if (h["run_id"], h["ticket_id"]) in judge
    ]
    j = [p[0]["verdict"] for p in pairs]
    h = [p[1]["verdict"] for p in pairs]
    n = len(pairs)
    per_question = {}
    for key in ("answers_question", "follows_policy", "uses_outdated_policy"):
        both = [(p[0][key], p[1][key]) for p in pairs if p[1][key] is not None]
        per_question[key] = (
            {"pairs": len(both), "agreement": sum(x == y for x, y in both) / len(both)}
            if both
            else None
        )
    return {
        "pairs": n,
        "per_question": per_question,
        "agreement": sum(x == y for x, y in zip(j, h, strict=True)) / n if n else None,
        "kappa": cohen_kappa(j, h),
        "judge_pass_rate": j.count("pass") / n if n else None,
        "human_pass_rate": h.count("pass") / n if n else None,
        "disagreements": [
            {
                "ticket_id": jg["ticket_id"],
                "judge": jg["verdict"],
                "human": hg["verdict"],
                "judge_reason": jg["reason"],
                "human_reason": hg["reason"],
            }
            for jg, hg in pairs
            if jg["verdict"] != hg["verdict"]
        ],
    }

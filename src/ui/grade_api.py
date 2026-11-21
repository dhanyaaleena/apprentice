"""Review tab, "Grade replies": you hand-check judged replies; the judge's verdict stays hidden
until you've decided, so it can't sway you."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.trace import TraceStore
from eval.judge import GradeStore, agreement
from eval.run_judge import HAND_CHECK
from policy.store import Policies

DB = Path("runs/calls.db")
Response = tuple[int, dict[str, Any]]


def _hand_check_set(grades: GradeStore) -> list[dict[str, Any]]:
    """The first HAND_CHECK judged replies, spread evenly across weeks (and so policy versions)."""
    judged = grades.grades(grader="judge")
    by_week: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for g in judged:
        by_week.setdefault((g["run_id"], g["week"]), []).append(g)
    for items in by_week.values():
        items.sort(key=lambda g: g["ticket_id"])
    ordered = sorted(
        (g for items in by_week.values() for g in items),
        key=lambda g: (by_week[(g["run_id"], g["week"])].index(g), g["run_id"], g["week"]),
    )
    return ordered[:HAND_CHECK]


def grading_state(root: Path) -> Response:
    if not (root / DB).exists():
        return 200, {"next": None, "done": 0, "total": 0, "agreement": None}
    grades, traces = GradeStore(root / DB), TraceStore(root / DB)
    wanted = _hand_check_set(grades)
    human = {(g["run_id"], g["ticket_id"]) for g in grades.grades(grader="human")}
    todo = [g for g in wanted if (g["run_id"], g["ticket_id"]) not in human]
    nxt = None
    if todo:
        g = todo[0]
        rows = [
            r
            for r in traces.page(g["run_id"], limit=100_000)["rows"]
            if r["ticket_id"] == g["ticket_id"]
        ]
        t = traces.detail(rows[0]["id"])
        policies = Policies.load(root)
        section = policies.section(t["gold_intent"], t["policy_version"] or "v1")
        nxt = {
            "run_id": g["run_id"],
            "ticket_id": g["ticket_id"],
            "week": t["week"],
            "policy_version": t["policy_version"],
            "message": t["message"],
            "true_intent": t["gold_intent"],
            "agent_intent": t["top_intent"],
            "section": {"id": section.id, "heading": section.heading, "text": section.text},
            "reply": t["reply"],
            "agent_section": t["policy_section"],
        }
    return 200, {
        "next": nxt,
        "done": len(wanted) - len(todo),
        "total": len(wanted),
        "agreement": agreement(grades),
    }


def submit_grade(root: Path, body: dict[str, Any]) -> Response:
    verdict, run_id, ticket_id = body.get("verdict"), body.get("run_id"), body.get("ticket_id")
    if (
        verdict not in ("pass", "fail")
        or not isinstance(run_id, str)
        or not isinstance(ticket_id, str)
    ):
        return 400, {"error": "verdict must be pass or fail, with run_id and ticket_id"}
    reason = body.get("reason") or ""
    if not isinstance(reason, str) or len(reason) > 2000:
        return 400, {"error": "reason must be text under 2,000 characters"}
    grades = GradeStore(root / DB)
    judged = {g["ticket_id"]: g for g in grades.grades(run_id, "judge")}
    if ticket_id not in judged:
        return 404, {"error": "that reply hasn't been judged"}
    j = judged[ticket_id]
    grades.save(
        {
            "run_id": run_id,
            "ticket_id": ticket_id,
            "week": j["week"],
            "policy_version": j["policy_version"],
            "grader": "human",
            "verdict": verdict,
            "reason": reason.strip() or None,
        }
    )
    return 200, {
        "judge": {
            k: j[k]
            for k in (
                "verdict",
                "reason",
                "answers_question",
                "follows_policy",
                "uses_outdated_policy",
                "cites_correct_section",
            )
        },
        "agree": j["verdict"] == verdict,
    }

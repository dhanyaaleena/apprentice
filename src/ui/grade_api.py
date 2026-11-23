"""Review tab, "Grade replies": you hand-check judged replies on the same three questions the
judge answers. The judge's answers stay hidden until you've decided, so they can't sway you, and
any grade can be reopened and changed."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.trace import TraceStore
from eval.judge import GradeStore, agreement
from eval.run_judge import HAND_CHECK
from policy.store import Policies

DB = Path("runs/calls.db")
Response = tuple[int, dict[str, Any]]
CRITERIA = ("answers_question", "follows_policy", "uses_outdated_policy")
JUDGE_FIELDS = ("verdict", "reason", *CRITERIA, "cites_correct_section")


def verdict_from(answers_question: bool, follows_policy: bool) -> str:
    """The same rule the judge uses: pass only if it answers the question and follows policy."""
    return "pass" if answers_question and follows_policy else "fail"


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


def _item(root: Path, traces: TraceStore, judge: dict[str, Any], mine: dict | None) -> dict:
    rows = [
        r
        for r in traces.page(judge["run_id"], limit=100_000)["rows"]
        if r["ticket_id"] == judge["ticket_id"]
    ]
    t = traces.detail(rows[0]["id"])
    section = Policies.load(root).section(t["gold_intent"], t["policy_version"] or "v1")
    item = {
        "run_id": judge["run_id"],
        "ticket_id": judge["ticket_id"],
        "week": t["week"],
        "policy_version": t["policy_version"],
        "message": t["message"],
        "true_intent": t["gold_intent"],
        "agent_intent": t["top_intent"],
        "section": {"id": section.id, "heading": section.heading, "text": section.text},
        "reply": t["reply"],
        "agent_section": t["policy_section"],
        "mine": None,
        "judge": None,
    }
    if mine:  # already graded: show your answers and, now, the judge's
        item["mine"] = {k: mine[k] for k in ("verdict", "reason", *CRITERIA)}
        item["judge"] = {k: judge[k] for k in JUDGE_FIELDS}
    return item


def grading_state(root: Path, run_id: str = "", ticket_id: str = "") -> Response:
    """The next reply to grade (or a specific one, to change it), progress and your history."""
    if not (root / DB).exists():
        return 200, {"next": None, "done": 0, "total": 0, "agreement": None, "history": []}
    grades, traces = GradeStore(root / DB), TraceStore(root / DB)
    wanted = _hand_check_set(grades)
    human = {(g["run_id"], g["ticket_id"]): g for g in grades.grades(grader="human")}
    todo = [g for g in wanted if (g["run_id"], g["ticket_id"]) not in human]

    pick = None
    if run_id and ticket_id:
        pick = next(
            (g for g in wanted if (g["run_id"], g["ticket_id"]) == (run_id, ticket_id)), None
        )
        if pick is None:
            return 404, {"error": "that reply isn't in the hand-check set"}
    elif todo:
        pick = todo[0]
    item = (
        _item(root, traces, pick, human.get((pick["run_id"], pick["ticket_id"]))) if pick else None
    )

    history = []
    for n, g in enumerate(wanted, start=1):
        h = human.get((g["run_id"], g["ticket_id"]))
        if h:
            history.append(
                {
                    "n": n,
                    "run_id": g["run_id"],
                    "ticket_id": g["ticket_id"],
                    "week": g["week"],
                    "policy_version": g["policy_version"],
                    "mine": h["verdict"],
                    "judge": g["verdict"],
                    "agree": h["verdict"] == g["verdict"],
                }
            )
    return 200, {
        "next": item,
        "done": len(wanted) - len(todo),
        "total": len(wanted),
        "agreement": agreement(grades),
        "history": history,
    }


def submit_grade(root: Path, body: dict[str, Any]) -> Response:
    """Save (or change) your grade. Returns the judge's answers to compare."""
    run_id, ticket_id = body.get("run_id"), body.get("ticket_id")
    if not isinstance(run_id, str) or not isinstance(ticket_id, str):
        return 400, {"error": "run_id and ticket_id are required"}
    answers = {k: body.get(k) for k in CRITERIA}
    if any(not isinstance(v, bool) for v in answers.values()):
        return 400, {"error": "answer all three questions (yes or no)"}
    reason = body.get("reason") or ""
    if not isinstance(reason, str) or len(reason) > 2000:
        return 400, {"error": "reason must be text under 2,000 characters"}
    grades = GradeStore(root / DB)
    judged = {g["ticket_id"]: g for g in grades.grades(run_id, "judge")}
    if ticket_id not in judged:
        return 404, {"error": "that reply hasn't been judged"}
    j = judged[ticket_id]
    verdict = verdict_from(answers["answers_question"], answers["follows_policy"])
    grades.save(
        {
            "run_id": run_id,
            "ticket_id": ticket_id,
            "week": j["week"],
            "policy_version": j["policy_version"],
            "grader": "human",
            "verdict": verdict,
            "reason": reason.strip() or None,
            **answers,
        }
    )
    return 200, {
        "mine": {"verdict": verdict, **answers},
        "judge": {k: j[k] for k in JUDGE_FIELDS},
        "agree": j["verdict"] == verdict,
    }

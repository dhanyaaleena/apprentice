"""Findings and build-progress views.

Findings come from the committed result files (docs/results/summary.json and friends), the same
numbers as the README; the three example tickets are looked up in runs/calls.db so the page can
open their full traces. Progress joins PLAN.md's checkboxes with docs/progress.json (what each
day built and found) and the recorded API spend per calendar day.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from ui.data import parse_plan

ARM_C = "sim-both-s0-full-classify-v1-reply-v1-claude-haiku-5-5"
ARM_A = "sim-frozen-s0-full-classify-v1-reply-v1-claude-haiku-5-5"
TICKETS = (
    (
        "fix",
        "A fix that worked",
        "train-06014",
        "The frozen agent answered pending_card_payment. In arm C, memory put a reviewer "
        "correction of exactly that mistake into the prompt, and Haiku got it right.",
    ),
    (
        "confident",
        "A confidently wrong small-model call",
        "train-01010",
        "One of the ten new intents. The small model, trained to week 5, had barely seen it and "
        "answered a neighbour with high confidence.",
    ),
)


def _read(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def findings_overview(root: Path) -> dict[str, Any]:
    res = root / "docs" / "results"
    summary = _read(res / "summary.json")
    if summary is None:
        return {"ready": False}
    db = root / "runs" / "calls.db"
    tickets = []
    if db.exists():
        with sqlite3.connect(db) as con:
            con.row_factory = sqlite3.Row
            for key, title, tid, note in TICKETS:
                c = con.execute(
                    "SELECT id, week, message, gold_intent, top_intent, route, small_confidence, "
                    "memory_version FROM traces WHERE run_id = ? AND ticket_id = ?",
                    (ARM_C, tid),
                ).fetchone()
                a = con.execute(
                    "SELECT id, top_intent FROM traces WHERE run_id = ? AND ticket_id = ?",
                    (ARM_A, tid),
                ).fetchone()
                if c:
                    tickets.append(
                        {
                            "key": key,
                            "title": title,
                            "note": note,
                            "ticket_id": tid,
                            **dict(c),
                            "frozen_intent": a["top_intent"] if a else None,
                            "frozen_trace_id": a["id"] if a else None,
                            "run_id": ARM_C,
                        }
                    )
            log = root / "runs" / ARM_C / "memory" / "gate_log.jsonl"
            if log.exists():
                first = next(
                    (
                        json.loads(x)
                        for x in log.read_text().splitlines()
                        if x.strip() and not json.loads(x)["accepted"]
                    ),
                    None,
                )
                if first:
                    broken = []
                    for b in first["broken"][:3]:
                        m = con.execute(
                            "SELECT message FROM traces WHERE ticket_id = ? LIMIT 1",
                            (b["ticket_id"],),
                        ).fetchone()
                        broken.append({**b, "message": m["message"] if m else ""})
                    tickets.insert(
                        1,
                        {
                            "key": "rejected",
                            "title": "A rejected update",
                            "run_id": ARM_C,
                            "week": first["week"],
                            "reason": first["reason"],
                            "candidate": first["candidate"],
                            "current": first["current"],
                            "broken": broken,
                        },
                    )
    return {
        "ready": True,
        "summary": summary,
        "seeds": _read(res / "compare-seeds.json"),
        "ablation": _read(res / "ablation-labels.json"),
        "router_fix": _read(res / "router-reference.json"),
        "tickets": tickets,
    }


def progress_overview(root: Path) -> dict[str, Any]:
    plan = parse_plan(root / "PLAN.md")
    notes = {d["day"]: d for d in (_read(root / "docs" / "progress.json") or {"days": []})["days"]}
    for phase in plan["phases"]:
        for d in phase["day_list"]:
            n = notes.get(d["number"], {})
            d.update(built=n.get("built"), result=n.get("result"), see=n.get("see"))
            done = sum(i["done"] for i in d["items"])
            d["status"] = n.get("status") or (
                "done" if d["complete"] else ("partial" if done else "todo")
            )
    spend = []
    db = root / "runs" / "calls.db"
    if db.exists():
        with sqlite3.connect(db) as con:
            # uses the covering calls_timeline index (llm.store), never the large JSON rows
            spend = [
                {"date": r[0], "usd": r[1], "calls": r[2]}
                for r in con.execute(
                    "SELECT date(ts, 'unixepoch', 'localtime') AS d, SUM(cost_usd), COUNT(*) "
                    "FROM calls WHERE cached = 0 GROUP BY d ORDER BY d"
                )
            ]
    return {**plan, "spend_by_day": spend, "spent_total": sum(s["usd"] for s in spend)}

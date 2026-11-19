"""Everything the dashboard shows, read from files on disk.

Model calls come from the SQLite call store (`runs/calls.db`, written by `llm.client`), and build
progress comes from the checkboxes in PLAN.md. Nothing here holds state or calls a model.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from llm.store import CallStore

RECENT_LIMIT = 50


def summarize_costs(db_path: Path) -> dict[str, Any]:
    if not db_path.exists():
        return {
            "totals": CallStore.empty_totals(),
            "by_run": [],
            "by_model": [],
            "by_role": [],
            "timeline": [],
            "recent": [],
        }
    store = CallStore(db_path)
    return {
        "totals": store.totals(),
        "by_run": store.group_by("run_id"),
        "by_model": store.group_by("model"),
        "by_role": store.group_by("role"),
        "timeline": store.timeline(),
        "recent": store.recent(RECENT_LIMIT),
    }


COLUMN_HELP = [
    ("id", "Call number, in the order calls were saved"),
    ("ts", "When the call happened"),
    ("run_id", "Which run it belongs to (e.g. smoke, or an experiment arm and seed)"),
    ("role", "What the call was for: agent, cheap_reply, rule_writer or judge"),
    ("model / requested_model", "The model that answered, and the one we asked for"),
    ("request_json", "The full prompt: system instructions, messages and settings, as sent"),
    ("response_json", "The full response: Claude's answer, any reasoning, stop reason, usage"),
    ("prompt_preview / reply_preview", "First 200 characters of each, for tables"),
    ("input_tokens / output_tokens", "Tokens read and written (plus prompt-cache token columns)"),
    ("cost_usd", "List-price cost of the call, from config/models.yaml"),
    ("latency_s", "How long the API call took"),
    ("cached", "1 if answered from the local response cache, 0 if sent to the API"),
    ("stop_reason", "Why the model stopped: end_turn, max_tokens, refusal, …"),
]


def _dir_size(path: Path) -> tuple[int, int]:
    files = [p for p in path.rglob("*") if p.is_file()] if path.exists() else []
    return len(files), sum(p.stat().st_size for p in files)


def storage_info(root: Path) -> dict[str, Any]:
    """Where everything is saved on disk, and how much is there."""
    db = root / "runs" / "calls.db"
    db_bytes = sum(p.stat().st_size for p in db.parent.glob("calls.db*")) if db.exists() else 0
    rows = CallStore(db).totals()["calls"] if db.exists() else 0
    cache_dir = root / ".cache" / "llm"
    cache_files, cache_bytes = _dir_size(cache_dir)
    return {
        "database": {
            "path": str(db.relative_to(root)),
            "absolute_path": str(db),
            "exists": db.exists(),
            "bytes": db_bytes,
            "rows": rows,
            "run_ids": CallStore(db).run_ids() if db.exists() else [],
        },
        "cache": {
            "path": str(cache_dir.relative_to(root)),
            "absolute_path": str(cache_dir),
            "files": cache_files,
            "bytes": cache_bytes,
        },
        "columns": [{"name": n, "meaning": m} for n, m in COLUMN_HELP],
    }


def search_calls(
    db_path: Path, *, query: str = "", run_id: str = "", offset: int = 0, limit: int = 50
) -> dict[str, Any]:
    if not db_path.exists():
        return {"total": 0, "offset": 0, "limit": limit, "rows": []}
    limit = max(1, min(limit, 200))
    return CallStore(db_path).search(query=query, run_id=run_id, offset=max(0, offset), limit=limit)


def call_detail(db_path: Path, call_id: int) -> dict[str, Any] | None:
    if not db_path.exists():
        return None
    return CallStore(db_path).detail(call_id)


PHASE_RE = re.compile(r"^\*\*Phase (\d+): (.+?) \(days? ([\d-]+)\)\*\*$")
DAY_RE = re.compile(r"^\*\*Day (\d+): (.+?)\*\*$")
ITEM_RE = re.compile(r"^- \[( |x|X)\] (.+)$")
DONE_RE = re.compile(r"^Done when: (.+)$")


def parse_plan(plan_path: Path) -> dict[str, Any]:
    """Phases, days and checklist items from PLAN.md's day-by-day section."""
    phases: list[dict[str, Any]] = []
    day: dict[str, Any] | None = None
    if not plan_path.exists():
        return {"phases": [], "items_done": 0, "items_total": 0, "current_day": None}
    for raw in plan_path.read_text().splitlines():
        line = raw.strip()
        if m := PHASE_RE.match(line):
            phases.append({"number": int(m[1]), "name": m[2], "days": m[3], "day_list": []})
            day = None
        elif (m := DAY_RE.match(line)) and phases:
            day = {"number": int(m[1]), "title": m[2], "items": [], "done_when": None}
            phases[-1]["day_list"].append(day)
        elif day is not None and (m := ITEM_RE.match(line)):
            day["items"].append({"text": m[2], "done": m[1] in "xX"})
        elif day is not None and (m := DONE_RE.match(line)):
            day["done_when"] = m[1]
        elif line.startswith("## ") and phases:
            break  # past the day-by-day section

    total = done = 0
    current = None
    for phase in phases:
        p_total = p_done = 0
        for d in phase["day_list"]:
            d_done = sum(i["done"] for i in d["items"])
            d["complete"] = bool(d["items"]) and d_done == len(d["items"])
            p_total += len(d["items"])
            p_done += d_done
            if current is None and not d["complete"]:
                current = d["number"]
        phase["items_total"], phase["items_done"] = p_total, p_done
        total += p_total
        done += p_done
    return {"phases": phases, "items_done": done, "items_total": total, "current_day": current}


def dashboard_state(root: Path) -> dict[str, Any]:
    return {
        "costs": summarize_costs(root / "runs" / "calls.db"),
        "plan": parse_plan(root / "PLAN.md"),
    }

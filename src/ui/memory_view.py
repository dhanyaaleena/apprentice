"""Memory view: each run's memory versions, the live pointer, what changed, and rollbacks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from memory.gate import gate_log
from memory.rules import prompt_tokens
from memory.store import CorruptMemory, MemoryStore


def _key(item: dict[str, Any]) -> str:
    return item.get("id") or item.get("ticket_id") or str(sorted(item.items()))


def memory_overview(root: Path, run_id: str = "", version: int | None = None) -> dict[str, Any]:
    runs = sorted(p.parent.name for p in (root / "runs").glob("*/memory") if p.is_dir())
    if not runs:
        return {"runs": [], "run": None}
    from ui.runs import preferred

    run = run_id if run_id in runs else (preferred(runs) or runs[0])
    store = MemoryStore(root / "runs" / run / "memory")
    live = store.live_version()
    versions = []
    for v in store.versions():
        try:
            m = store.load(v)
            versions.append(
                {
                    "version": v,
                    "parent": m.parent,
                    "examples": len(m.examples),
                    "rules": len(m.rules),
                    "prompt_tokens": prompt_tokens(m.rules)["total_added"],
                    "note": m.note,
                    "created": m.created,
                    "live": v == live,
                    "ok": True,
                }
            )
        except CorruptMemory:
            versions.append({"version": v, "ok": False, "live": v == live})
    shown = version if version in store.versions() else live
    detail = None
    if shown is not None:
        m = store.load(shown)
        parent = store.load(m.parent) if m.parent is not None else None
        before_ex = {_key(e) for e in parent.examples} if parent else set()
        before_rules = {_key(r) for r in parent.rules} if parent else set()
        detail = {
            "version": m.version,
            "parent": m.parent,
            "note": m.note,
            "hash": m.hash,
            "live": shown == live,
            "rules": [{**r, "new": _key(r) not in before_rules} for r in m.rules],
            "examples": [{**e, "new": _key(e) not in before_ex} for e in m.examples],
            "removed_rules": [
                r
                for r in (parent.rules if parent else ())
                if _key(r) not in {_key(x) for x in m.rules}
            ],
        }
    return {
        "runs": runs,
        "run": run,
        "live": live,
        "versions": versions,
        "detail": detail,
        "pointer_log": store.pointer_log()[-50:],
        "gate_log": gate_log(store.dir)[-50:],
    }

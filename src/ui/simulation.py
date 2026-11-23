"""Simulation view: each arm's week-by-week results from runs/<run_id>/weeks.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from memory.gate import gate_log
from memory.store import CorruptMemory, MemoryStore


def simulation_overview(root: Path) -> dict[str, Any]:
    runs = []
    for path in sorted((root / "runs").glob("sim-*/weeks.json")):
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        weeks = data.get("weeks", [])
        scored = [w for w in weeks if w.get("accuracy") is not None]
        tickets = sum(w["tickets"] for w in weeks)
        data["tickets"] = tickets
        data["mean_accuracy"] = (
            sum(w["accuracy"] * w["tickets"] for w in scored) / sum(w["tickets"] for w in scored)
            if scored
            else None
        )
        add_memory(path.parent / "memory", weeks)
        data["mtime"] = path.stat().st_mtime
        runs.append(data)
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return {"runs": runs}


def add_memory(memory_dir: Path, weeks: list[dict[str, Any]]) -> None:
    """For learning arms: the memory version each week ran with (the last one the gate accepted
    in an earlier week), and the gate's accepts and rejects after that week."""
    if not memory_dir.exists():
        return
    store, log = MemoryStore(memory_dir), gate_log(memory_dir)
    for w in weeks:
        before = [g for g in log if g.get("week", 0) < w["week"] and g["accepted"]]
        used = before[-1]["candidate"] if before else 0
        this = [g for g in log if g.get("week") == w["week"]]
        try:
            m = store.load(used) if used else None
        except (CorruptMemory, FileNotFoundError):
            m = None
        w["memory"] = {
            "version": used,
            "examples": len(m.examples) if m else 0,
            "rules": len(m.rules) if m else 0,
            "accepted": sum(g["accepted"] for g in this),
            "rejected": sum(not g["accepted"] for g in this),
        }

"""Simulation view: each arm's week-by-week results from runs/<run_id>/weeks.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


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
        data["mtime"] = path.stat().st_mtime
        runs.append(data)
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return {"runs": runs}

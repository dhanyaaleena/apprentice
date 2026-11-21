"""Results view: eval summaries per arm, calibration before/after, and model comparisons on dev."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from agent.trace import TraceStore
from eval.metrics import percentile, reliability
from llm.config import load_models_config

DB = Path("runs/calls.db")


def _summaries(root: Path) -> list[dict[str, Any]]:
    out = []
    for path in sorted((root / "runs").glob("*/summary.json")):
        try:
            out.append(json.loads(path.read_text()))
        except json.JSONDecodeError:
            continue
    return out


def results_overview(root: Path, run_id: str = "") -> dict[str, Any]:
    summaries = _summaries(root)
    store = TraceStore(root / DB) if (root / DB).exists() else None
    in_use = None
    if (root / "config/models.yaml").exists():
        in_use = load_models_config(root / "config/models.yaml").model_for("agent")
    selected = (
        next((s for s in summaries if s["run_id"] == run_id), None)
        or next((s for s in summaries if s.get("model") == in_use), None)
        or (summaries[0] if summaries else None)
    )

    diagram = None
    if selected and store:
        rows = [
            r for r in store.page(selected["run_id"], limit=100_000)["rows"] if r["error"] is None
        ]
        details = [store.detail(r["id"]) for r in rows]
        correct = [bool(d["correct"]) for d in details]
        raw = [d["top_score"] for d in details]
        cal = [d["calibrated_score"] for d in details]
        diagram = {
            "raw": reliability(raw, correct),
            "calibrated": reliability(cal, correct) if all(c is not None for c in cal) else [],
        }

    models = benchmark(root, store) if store else []
    calibrations = []
    for path in sorted((root / "data/calibration").glob("*.json")):
        d = json.loads(path.read_text())
        calibrations.append({"name": d["name"], "n_fit": d["n_fit"], "points": len(d["xs"])})
    return {
        "summaries": summaries,
        "selected": selected,
        "diagram": diagram,
        "models": models,
        "calibrations": calibrations,
    }


CANARY_SIZE = 200


def wilson_interval(right: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence range for an accuracy measured on n tickets."""
    if n == 0:
        return 0.0, 1.0
    p = right / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def benchmark(root: Path, store: TraceStore) -> list[dict[str, Any]]:
    """Every model run on the 200 canary dev tickets (classification only), side by side."""
    if not (root / "config/models.yaml").exists():
        return []
    config = load_models_config(root / "config/models.yaml")
    in_use = config.model_for("agent")
    rows = []
    for r in store.runs():
        if not r["run_id"].startswith("day4-canary-") or not r["model"]:
            continue
        traces = [t for t in store.page(r["run_id"], limit=100_000)["rows"] if t["error"] is None]
        if not traces:
            continue
        n, right = len(traces), sum(t["correct"] for t in traces)
        lo, hi = wilson_interval(right, n)
        model = r["model"]
        price = config.models.get(model)
        rows.append(
            {
                "run_id": r["run_id"],
                "model": model,
                "provider": price.provider if price else "unknown",
                "in_use": model == in_use,
                "tickets": n,
                "complete": n >= CANARY_SIZE,
                "accuracy": right / n,
                "accuracy_low": lo,
                "accuracy_high": hi,
                "top3_accuracy": sum(t["in_top3"] for t in traces) / n,
                "cost_per_1000": 1000 * sum(t["cost_usd"] or 0 for t in traces) / n,
                "latency_p50_s": percentile(
                    [t["latency_s"] for t in traces if t["latency_s"]], 0.5
                ),
                "price_in": price.input if price else None,
                "price_out": price.output if price else None,
            }
        )
    return sorted(rows, key=lambda m: m["cost_per_1000"])

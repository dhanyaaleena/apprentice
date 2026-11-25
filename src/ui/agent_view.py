"""Agent view: runs of the agent, per-ticket traces, common mistakes and confidence vs accuracy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.trace import TraceStore
from llm.config import load_models_config

DB = Path("runs/calls.db")


def _store(root: Path) -> TraceStore | None:
    return TraceStore(root / DB) if (root / DB).exists() else None


def agent_overview(root: Path, run_id: str = "") -> dict[str, Any]:
    store = _store(root)
    runs = store.runs() if store else []
    if not runs:
        return {"runs": [], "run": None}
    run = next((r for r in runs if r["run_id"] == run_id), None) or _default_run(root, runs)
    rid = run["run_id"]
    rows = store.page(rid, limit=100_000)["rows"]
    lat = sorted(r["latency_s"] for r in rows if r["latency_s"] is not None and r["error"] is None)
    n_ok = sum(r["error"] is None for r in rows)
    run = {
        **run,
        "p50_latency_s": lat[len(lat) // 2] if lat else None,
        "p90_latency_s": lat[min(len(lat) - 1, int(0.9 * len(lat)))] if lat else None,
        "cost_per_1000": 1000 * (run["cost_usd"] or 0) / n_ok if n_ok else None,
    }
    intents = sorted({r["gold_intent"] for r in rows}, key=str.lower)
    return {
        "runs": runs,
        "run": run,
        "confusions": store.confusions(rid),
        "buckets": store.confidence_buckets(rid),
        "intents": intents,
    }


def trace_page(root: Path, run_id: str, **filters: Any) -> dict[str, Any]:
    store = _store(root)
    if store is None:
        return {"total": 0, "offset": 0, "limit": 50, "rows": []}
    limit = max(1, min(int(filters.pop("limit", 50)), 200))
    offset = max(0, int(filters.pop("offset", 0)))
    return store.page(run_id, offset=offset, limit=limit, **filters)


def trace_detail(root: Path, trace_id: int) -> dict[str, Any] | None:
    store = _store(root)
    return store.detail(trace_id) if store else None


def _default_run(root: Path, runs: list[dict[str, Any]]) -> dict[str, Any]:
    """The main arm-C run if present; else the newest run of the model the agent uses now."""
    from ui.runs import preferred

    main = preferred([r["run_id"] for r in runs])
    if main:
        return next(r for r in runs if r["run_id"] == main)
    config_path = root / "config/models.yaml"
    if config_path.exists():
        in_use = load_models_config(config_path).model_for("agent")
        for r in runs:  # newest first
            if r["model"] == in_use:
                return r
    return runs[0]

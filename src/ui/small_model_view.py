"""Small model view: the slow loop's weekly training sets (Day 16), later its models and routing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.trace import TraceStore
from small_model.dataset import TrainSetStore, label_counts, read
from small_model.registry import ModelRegistry


def train_sets_overview(
    root: Path, run_id: str = "", week: int | None = None, variant: str = "full"
) -> dict[str, Any]:
    db = root / "runs" / "calls.db"
    if not db.exists():
        return {"runs": [], "run": None}
    sets = TrainSetStore(db).sets()
    runs = sorted({s["run_id"] for s in sets})
    if not runs:
        return {"runs": [], "run": None}
    run = run_id if run_id in runs else runs[0]
    mine = [s for s in sets if s["run_id"] == run]
    variants = sorted({s["variant"] for s in mine}, key=lambda v: v != "full")
    variant = variant if variant in variants else variants[0]
    weeks = [s for s in mine if s["variant"] == variant]
    chosen = next((s for s in weeks if s["week"] == week), weeks[-1] if weeks else None)
    detail = None
    if chosen:
        path = root / chosen["path"]
        rows = read(path) if path.exists() else []
        gold = _gold(db, run, chosen["week"])
        wrong = [
            {**r, "true_intent": gold.get(r["ticket_id"], "")}
            for r in rows
            if r["source"] == "model" and gold.get(r["ticket_id"]) not in (None, r["label"])
        ]
        detail = {
            **chosen,
            "missing_file": not path.exists(),
            "intents": label_counts(rows),
            "model_wrong": wrong[:60],
            "sample": [r for r in rows if r["week"] == chosen["week"]][:40],
        }
    models = ModelRegistry(db).models(run)
    for m in models:
        m["metrics"].pop("per_intent", None)  # large; not needed for the overview
    doc = root / "docs" / "decisions" / "day18-encoder.md"
    decision = (
        next(
            (ln.strip() for ln in doc.read_text().splitlines() if ln.startswith("**Decision")), None
        )
        if doc.exists()
        else None
    )
    return {
        "decision": decision,
        "models": models,
        "runs": runs,
        "run": run,
        "variants": variants,
        "variant": variant,
        "weeks": weeks,
        "detail": detail,
    }


def _gold(db: Path, run_id: str, up_to_week: int) -> dict[str, str]:
    traces = TraceStore(db)
    return {
        t["ticket_id"]: t["gold_intent"]
        for w in range(1, up_to_week + 1)
        for t in traces.week_rows(run_id, w)
    }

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
    studies = studies_overview(root, db)
    sets = TrainSetStore(db).sets()
    runs = sorted({s["run_id"] for s in sets})
    if not runs:
        return {"runs": [], "run": None, "studies": studies}
    from ui.runs import MAIN, preferred

    run = run_id if run_id in runs else (preferred(runs, MAIN[::-1]) or runs[0])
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
    final = root / "docs" / "decisions" / "finetune-final.md"
    doc = final if final.exists() else root / "docs" / "decisions" / "day18-encoder.md"
    decision = (
        next(
            (ln.strip() for ln in doc.read_text().splitlines() if ln.startswith("**Decision")), None
        )
        if doc.exists()
        else None
    )
    try:
        from small_model.run_router import RouterStore

        routers = RouterStore(db).rows(run)
    except Exception:  # noqa: BLE001 - the view must load even before Day 19 ran
        routers = []
    try:
        import json as _json

        from small_model.deploy_gate import GateLog, LivePointer

        live = LivePointer(root / "runs" / run / "small_models")
        gate = GateLog(db).rows(run)
        for g in gate:
            card = root / g["card_path"] if g.get("card_path") else None
            g["card"] = _json.loads(card.read_text()) if card and card.exists() else None
        deploy = {"live": live.get(), "history": live.history(), "decisions": gate}
    except Exception:  # noqa: BLE001 - the view must load before Day 20 ran
        deploy = {"live": None, "history": [], "decisions": []}
    return {
        "deploy": deploy,
        "routers": routers,
        "decision": decision,
        "studies": studies,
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


def studies_overview(root: Path, db: Path) -> list[dict[str, Any]]:
    """Fine-tuning studies (run ids `study-<name>`): both models' dev accuracy by training size,
    and the written finding."""
    by: dict[str, list[dict[str, Any]]] = {}
    for m in ModelRegistry(db).models():
        if m["run_id"].startswith("study-"):
            by.setdefault(m["run_id"], []).append(m)
    out = []
    for run_id, models in sorted(by.items()):
        name = run_id.removeprefix("study-")
        doc = root / "docs" / "decisions" / f"finetune-study-{name.replace('_', '-')}.md"
        finding = None
        if doc.exists():
            finding = next(
                (
                    ln.replace("**Finding:**", "").strip()
                    for ln in doc.read_text().splitlines()
                    if ln.startswith("**Finding")
                ),
                None,
            )
        points = [
            {
                "size": m["week"],
                "kind": m["kind"],
                "variant": m["variant"],
                "accuracy": m["metrics"]["accuracy"],
                "unseen_confident": m["metrics"].get("unseen_confident"),
                "unseen_tickets": m["metrics"].get("unseen_tickets"),
                "best_epoch": m["training"].get("best_epoch"),
                "epochs": m["training"].get("epochs"),
                "macro_f1": m["metrics"].get("macro_f1"),
                "train_seconds": m["training"].get("train_seconds"),
                "eval_set": m["metrics"].get("eval_set", "dev"),
            }
            for m in models
        ]
        out.append(
            {
                "name": name,
                "run_id": run_id,
                "finding": finding,
                "points": sorted(points, key=lambda p: (p["kind"], p["size"])),
            }
        )
    return out

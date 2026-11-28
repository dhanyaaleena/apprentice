"""The small model as the browser needs it, for the Overview's "Try it" box.

The baseline small model is all-MiniLM-L6-v2 embeddings plus a linear layer, and the router is a
temperature and a threshold (plus an optional per-intent guard). The page embeds the visitor's
message in the browser with the same MiniLM (transformers.js, fp16: the same top intent as the
Python model on 300 dev tickets, confidence within 0.001), then applies these weights, so the box
works on the static snapshot with no server and no API cost.

The model is a run's live small model (its LIVE pointer) and that week's router, read from the run
files. Weights are rounded to 6 decimals to keep the JSON small.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from small_model.baseline import LinearModel
from ui.runs import MAIN

BROWSER_EMBEDDER = "Xenova/all-MiniLM-L6-v2"  # the ONNX export of the same model
# the arm C run whose router picks its threshold against Haiku with memory, if it has run
PREFERRED = (MAIN[0] + "-ref-memory", MAIN[0])


def _round(rows: Any) -> Any:
    return [[round(float(v), 6) for v in r] for r in rows]


def demo_model(root: Path, run_id: str = "") -> dict[str, Any]:
    runs = [run_id] if run_id else list(PREFERRED)
    for run in runs:
        if not run_id and not (root / "runs" / run / "weeks.json").exists():
            continue  # still running (weeks.json is written when a run finishes)
        folder = root / "runs" / run / "small_models"
        live = folder / "LIVE"
        if not live.exists() or live.read_text().strip() in ("", "none"):
            continue
        name = live.read_text().strip()
        week = int(name.rsplit("week", 1)[1])
        router_path = root / "runs" / run / "routers" / f"{name}.json"
        if not router_path.exists():
            continue
        model = LinearModel.load(folder / f"{name}.npz")
        router = json.loads(router_path.read_text())
        calib = router.get("calib", {})
        return {
            "ready": True,
            "run_id": run,
            "model": name,
            "week": week,
            "embedder": model.embedder,
            "browser_embedder": BROWSER_EMBEDDER,
            "classes": model.classes,
            "weights": _round(model.weights),
            "bias": [round(float(b), 6) for b in model.bias],
            "temperature": router["temperature"],
            "threshold": router["threshold"],
            "protect": router.get("protect", []),
            "protect_top_k": router.get("protect_top_k", 2),
            "reference": calib.get("reference", "haiku, no memory"),
            "coverage_dev": calib.get("coverage"),
        }
    return {"ready": False}

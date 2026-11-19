"""Dataset view: the committed splits (data/splits/splits.json) joined with the Banking77 text."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from sim.banking77 import RAW_DIR, Ticket, load_all

SPLITS = Path("data/splits/splits.json")
SPLIT_LABELS = {
    "dev": "Dev",
    "canary": "Canary",
    "eval_weekly": "Weekly eval",
    "eval_full": "Full eval",
}


def _load(root: Path) -> tuple[dict[str, Any] | None, dict[str, Ticket] | None]:
    splits_path = root / SPLITS
    splits = json.loads(splits_path.read_text()) if splits_path.exists() else None
    raw = root / RAW_DIR
    tickets = (
        load_all(raw) if (raw / "train.csv").exists() and (raw / "test.csv").exists() else None
    )
    return splits, tickets


def split_ids(splits: dict[str, Any], name: str) -> list[str] | None:
    if name.startswith("week") and name[4:] in splits["stream_weeks"]:
        return splits["stream_weeks"][name[4:]]
    if name in SPLIT_LABELS:
        return splits[name]
    return None


def dataset_overview(root: Path) -> dict[str, Any]:
    splits, tickets = _load(root)
    if splits is None:
        return {"ready": False, "reason": "No splits yet. Run `make splits`."}
    cfg = splits["config"]["stream"]
    drift = splits["drift_intents"]
    overview: dict[str, Any] = {
        "ready": True,
        "has_text": tickets is not None,
        "drift_intents": drift,
        "drift_week": cfg["drift_intents_week"],
        "policy_v2_week": cfg["policy_v2_week"],
        "sizes": {
            "stream": sum(len(v) for v in splits["stream_weeks"].values()),
            "weeks": len(splits["stream_weeks"]),
            "dev": len(splits["dev"]),
            "canary": len(splits["canary"]),
            "eval_weekly": len(splits["eval_weekly"]),
            "eval_full": len(splits["eval_full"]),
        },
        "splits": [{"key": f"week{w}", "label": f"Week {w}"} for w in splits["stream_weeks"]]
        + [{"key": k, "label": v} for k, v in SPLIT_LABELS.items()],
        "source": splits["source"],
    }
    if tickets is None:
        overview["reason"] = (
            "Ticket text not downloaded. Run `make data` to see intents and messages."
        )
        return overview

    drift_set = set(drift)
    columns = [f"week{w}" for w in splits["stream_weeks"]] + ["dev", "eval_full"]
    per_split = {c: Counter(tickets[i].intent for i in split_ids(splits, c) or []) for c in columns}
    intents = sorted({t.intent for t in tickets.values()}, key=lambda n: (n not in drift_set, n))
    overview["weeks"] = [
        {
            "week": int(w),
            "tickets": len(ids),
            "drift_tickets": sum(tickets[i].intent in drift_set for i in ids),
            "intents": len({tickets[i].intent for i in ids}),
        }
        for w, ids in splits["stream_weeks"].items()
    ]
    overview["intent_columns"] = columns
    overview["intents"] = [
        {"intent": n, "drift": n in drift_set, "counts": [per_split[c][n] for c in columns]}
        for n in intents
    ]
    overview["n_intents"] = len(intents)
    return overview


def browse_tickets(
    root: Path, *, split: str, intent: str = "", query: str = "", offset: int = 0, limit: int = 50
) -> dict[str, Any]:
    splits, tickets = _load(root)
    if splits is None or tickets is None:
        return {"total": 0, "offset": 0, "limit": limit, "rows": []}
    ids = split_ids(splits, split)
    if ids is None:
        raise ValueError(f"unknown split {split!r}")
    drift = set(splits["drift_intents"])
    q = query.lower()
    rows = [
        {
            "id": i,
            "text": tickets[i].text,
            "intent": tickets[i].intent,
            "drift": tickets[i].intent in drift,
        }
        for i in ids
        if (not intent or tickets[i].intent == intent) and (not q or q in tickets[i].text.lower())
    ]
    limit = max(1, min(limit, 200))
    offset = max(0, offset)
    return {
        "total": len(rows),
        "offset": offset,
        "limit": limit,
        "rows": rows[offset : offset + limit],
    }

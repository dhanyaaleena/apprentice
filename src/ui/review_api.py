"""Review tab endpoints, as plain functions returning (HTTP status, JSON body)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from review.practice import add_practice_items, intent_catalog, load_inputs
from review.store import ReviewStore

DB = Path("runs/calls.db")
MAX_PRACTICE_BATCH = 50

Response = tuple[int, dict[str, Any]]


def _store(root: Path) -> ReviewStore:
    return ReviewStore(root / DB)


def _intent_names(root: Path) -> set[str]:
    splits, tickets = load_inputs(root)
    return {c["intent"] for c in intent_catalog(splits, tickets)}


def get_state(root: Path) -> Response:
    store = _store(root)
    return 200, {"next": store.next_pending(), "stats": store.stats(), "history": store.history(20)}


def get_intents(root: Path) -> Response:
    try:
        splits, tickets = load_inputs(root)
    except FileNotFoundError as e:
        return 404, {"error": str(e)}
    return 200, {"intents": intent_catalog(splits, tickets)}


def post_submit(root: Path, item_id: int, body: dict[str, Any]) -> Response:
    intent = body.get("reviewer_intent")
    if not isinstance(intent, str) or intent not in _intent_names(root):
        return 400, {"error": "reviewer_intent must be one of the 77 intents"}
    reply_ok = body.get("reply_ok")
    if reply_ok not in (True, False, None):
        return 400, {"error": "reply_ok must be true, false or null"}
    note = body.get("note") or ""
    if not isinstance(note, str) or len(note) > 2000:
        return 400, {"error": "note must be text under 2,000 characters"}
    try:
        decided = _store(root).submit(item_id, reviewer_intent=intent, reply_ok=reply_ok, note=note)
    except KeyError:
        return 404, {"error": "no such review item"}
    except ValueError as e:
        return 409, {"error": str(e)}
    return 200, {"decided": decided}


def post_skip(root: Path, item_id: int) -> Response:
    _store(root).skip(item_id)
    return 200, {"ok": True}


def post_practice(root: Path, body: dict[str, Any]) -> Response:
    n = body.get("n", 10)
    if not isinstance(n, int) or not 1 <= n <= MAX_PRACTICE_BATCH:
        return 400, {"error": f"n must be a whole number from 1 to {MAX_PRACTICE_BATCH}"}
    try:
        splits, tickets = load_inputs(root)
    except FileNotFoundError as e:
        return 404, {"error": str(e)}
    return 200, {"added": add_practice_items(_store(root), splits, tickets, n)}

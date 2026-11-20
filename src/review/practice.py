"""Practice reviews: real dev-set messages for a person to label, before the agent exists.

    make review-seed N=20

Dev tickets only. Dev is never used for learning, so practice labels can't leak into any loop.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from review.store import ReviewStore
from sim.banking77 import RAW_DIR, Ticket, load_all

PRACTICE_RUN = "practice"
SPLITS = Path("data/splits/splits.json")


def add_practice_items(
    store: ReviewStore, splits: dict[str, Any], tickets: dict[str, Ticket], n: int
) -> int:
    """Queue up to `n` unseen dev tickets, in a fixed shuffled order. Returns how many."""
    order = sorted(splits["dev"])
    random.Random(0).shuffle(order)
    done = store.queued_ticket_ids(PRACTICE_RUN)
    added = 0
    for ticket_id in order:
        if added >= n:
            break
        if ticket_id in done:
            continue
        t = tickets[ticket_id]
        store.enqueue(
            run_id=PRACTICE_RUN,
            ticket_id=t.id,
            message=t.text,
            gold_intent=t.intent,
            source="practice",
            selected_reason="practice",
        )
        added += 1
    return added


def intent_catalog(splits: dict[str, Any], tickets: dict[str, Ticket]) -> list[dict[str, Any]]:
    """The 77 intents, each with two example messages from dev, for the reviewer's picker."""
    examples: dict[str, list[str]] = {}
    for ticket_id in sorted(splits["dev"]):
        t = tickets[ticket_id]
        examples.setdefault(t.intent, [])
        if len(examples[t.intent]) < 2:
            examples[t.intent].append(t.text)
    drift = set(splits["drift_intents"])
    names = sorted({t.intent for t in tickets.values()}, key=str.lower)
    return [{"intent": n, "drift": n in drift, "examples": examples.get(n, [])} for n in names]


def load_inputs(root: Path) -> tuple[dict[str, Any], dict[str, Ticket]]:
    splits_path = root / SPLITS
    if not splits_path.exists():
        raise FileNotFoundError("no splits yet; run `make splits`")
    return json.loads(splits_path.read_text()), load_all(root / RAW_DIR)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    args = parser.parse_args()
    splits, tickets = load_inputs(Path.cwd())
    added = add_practice_items(ReviewStore(), splits, tickets, args.n)
    print(f"added {added} practice tickets to the review queue; open `make ui` → Review")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

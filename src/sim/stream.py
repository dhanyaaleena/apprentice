"""The ticket stream, week by week, with its two drift events (PLAN.md, "Scope and data").

- Drift 1: ten intents never appear before `drift_intents_week` (week 5).
- Drift 2: from `policy_v2_week` (week 6) replies must follow policy v2.

A subset (`per_week`) is a fixed, seeded sample of each week, the same for every arm, so arms
are always compared on exactly the same tickets.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

SUBSET_SEED = 1234


@dataclass(frozen=True)
class Week:
    number: int
    ticket_ids: tuple[str, ...]
    policy_version: str  # v1 or v2
    new_intents_live: bool  # the drift intents can appear this week
    events: tuple[str, ...]  # what changes this week, for logs and the dashboard


def weeks(splits: dict[str, Any], per_week: int = 0, only: int = 0) -> list[Week]:
    """The stream as weeks. `per_week` > 0 takes a fixed sample of each week; `only` caps weeks."""
    cfg = splits["config"]["stream"]
    drift_week, v2_week = cfg["drift_intents_week"], cfg["policy_v2_week"]
    out = []
    for key in sorted(splits["stream_weeks"], key=int):
        n = int(key)
        if only and n > only:
            break
        ids = list(splits["stream_weeks"][key])
        if per_week and per_week < len(ids):
            ids = sorted(random.Random(SUBSET_SEED + n).sample(ids, per_week))
        events = []
        if n == drift_week:
            events.append(f"{len(splits['drift_intents'])} new intents start arriving")
        if n == v2_week:
            events.append("policy v2 takes effect")
        out.append(
            Week(n, tuple(ids), "v2" if n >= v2_week else "v1", n >= drift_week, tuple(events))
        )
    return out

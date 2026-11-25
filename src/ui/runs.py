"""Which runs the dashboard opens on: the main full-size runs, not whatever ran last."""

from __future__ import annotations

from collections.abc import Sequence

MODEL = "claude-haiku-5-5"
MAIN = (  # arm C, B, A at full size, seed 0
    f"sim-both-s0-full-classify-v1-reply-v1-{MODEL}",
    f"sim-fast-s0-full-classify-v1-reply-v1-{MODEL}",
    f"sim-frozen-s0-full-classify-v1-reply-v1-{MODEL}",
)


def preferred(run_ids: Sequence[str], order: Sequence[str] = MAIN) -> str | None:
    """The first of `order` that exists, else None."""
    have = set(run_ids)
    return next((r for r in order if r in have), None)

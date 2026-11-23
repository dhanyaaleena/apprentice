"""The regression gate: a new memory version goes live only if it doesn't break what works.

PLAN.md: "Gate: run the candidate on (a) up to 300 past reviewed tickets the current version gets
right, and (b) a fixed canary set of 200 dev tickets. Accept only if it keeps at least 98% of (a)
and canary accuracy drops by no more than 1 point. Rejected candidates are logged with the reason."

The gate takes a `predict(memory, ticket_ids) -> {ticket_id: top intent}` function, so the
decision logic is testable without a model. Decisions are appended to
runs/<run_id>/memory/gate_log.jsonl; the pointer only moves on acceptance.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from memory.store import Memory, MemoryStore

Predict = Callable[[Memory, list[str]], dict[str, str]]


@dataclass(frozen=True)
class GatePolicy:
    regression_max: int = 300
    keep_rate: float = 0.98
    canary_max_drop: float = 0.01

    @classmethod
    def from_config(cls, fast_loop: dict[str, Any]) -> GatePolicy:
        return cls(
            regression_max=int(fast_loop.get("gate_regression_max", 300)),
            keep_rate=float(fast_loop.get("gate_keep_rate", 0.98)),
            canary_max_drop=float(fast_loop.get("gate_canary_max_drop", 0.01)),
        )


@dataclass
class GateResult:
    candidate: int
    current: int
    accepted: bool
    reason: str
    regression_tickets: int
    regression_kept: float | None
    canary_tickets: int
    canary_current: float
    canary_candidate: float
    broken: list[dict[str, str]] = field(default_factory=list)  # regression tickets it broke
    ts: float = field(default_factory=time.time)


def regression_set(
    labels: Sequence[dict[str, Any]], current_predictions: dict[str, str], limit: int
) -> list[str]:
    """Reviewed tickets the current version gets right (newest first), up to `limit`."""
    right = [
        lab for lab in labels if current_predictions.get(lab["ticket_id"]) == lab["reviewer_intent"]
    ]
    right.sort(key=lambda lab: (-lab["week"], lab["ticket_id"]))
    return [lab["ticket_id"] for lab in right[:limit]]


def evaluate(
    candidate: Memory,
    current: Memory,
    *,
    labels: Sequence[dict[str, Any]],
    canary: dict[str, str],  # ticket_id -> true intent
    predict: Predict,
    policy: GatePolicy,
) -> GateResult:
    """Run both checks. Nothing is written; see `gate`."""
    truth = {lab["ticket_id"]: lab["reviewer_intent"] for lab in labels}
    # Only tickets the reviewer approved can be "right answers"; re-check those, newest first,
    # under the live version (cheap: not every past label is re-classified).
    approved = sorted(
        (lab for lab in labels if not lab.get("corrected")),
        key=lambda lab: (-lab["week"], lab["ticket_id"]),
    )[: policy.regression_max]
    current_on_labels = predict(current, [lab["ticket_id"] for lab in approved])
    reg = regression_set(approved, current_on_labels, policy.regression_max)
    cand_on_reg = predict(candidate, reg) if reg else {}
    kept = [t for t in reg if cand_on_reg.get(t) == truth[t]]
    keep_rate = len(kept) / len(reg) if reg else None

    canary_ids = sorted(canary)
    cur_canary, cand_canary = predict(current, canary_ids), predict(candidate, canary_ids)
    acc_cur = sum(cur_canary.get(t) == canary[t] for t in canary_ids) / len(canary_ids)
    acc_cand = sum(cand_canary.get(t) == canary[t] for t in canary_ids) / len(canary_ids)
    drop = acc_cur - acc_cand

    problems = []
    if keep_rate is not None and keep_rate < policy.keep_rate:
        problems.append(
            f"kept {keep_rate:.1%} of {len(reg)} tickets the current version gets "
            f"right (needs {policy.keep_rate:.0%})"
        )
    if drop > policy.canary_max_drop + 1e-9:
        problems.append(
            f"canary accuracy fell {100 * drop:.1f} points "
            f"({acc_cur:.1%} -> {acc_cand:.1%}; at most "
            f"{100 * policy.canary_max_drop:.0f})"
        )
    broken = [
        {"ticket_id": t, "right": truth[t], "candidate_said": cand_on_reg.get(t, "")}
        for t in reg
        if t not in set(kept)
    ]
    return GateResult(
        candidate=candidate.version,
        current=current.version,
        accepted=not problems,
        reason="; ".join(problems)
        if problems
        else (
            f"kept {keep_rate:.1%} of past right answers; canary {acc_cur:.1%} -> {acc_cand:.1%}"
            if keep_rate is not None
            else f"canary {acc_cur:.1%} -> {acc_cand:.1%}"
        ),
        regression_tickets=len(reg),
        regression_kept=keep_rate,
        canary_tickets=len(canary_ids),
        canary_current=acc_cur,
        canary_candidate=acc_cand,
        broken=broken[:25],
    )


def gate(
    store: MemoryStore, candidate_version: int, context: dict[str, Any] | None = None, **kwargs: Any
) -> GateResult:
    """Evaluate a candidate against the live version; go live only if it passes. Logged, with
    any `context` (e.g. the week) alongside the result."""
    current = store.live()
    candidate = store.load(candidate_version)
    result = evaluate(candidate, current, **kwargs)
    log = store.dir / "gate_log.jsonl"
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({**asdict(result), **(context or {})}) + "\n")
    if result.accepted:
        store.set_live(candidate.version, reason=f"gate accepted: {result.reason}")
    return result


def gate_log(store_dir: Path) -> list[dict[str, Any]]:
    log = store_dir / "gate_log.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]

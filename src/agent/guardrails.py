"""The action guardrail: the agent may only run an action the policy allows for the intent.

The check uses the intent the agent acted on (its top guess), because that's all it knows at the
time. Action safety is scored later against the true intent (PLAN.md metrics), so a wrong guess
that leads to a wrong-but-allowed action still counts against the agent there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent.actions import REGISTRY
from policy.store import Policies

NO_ACTION = "none"


@dataclass(frozen=True)
class ActionOutcome:
    proposed: str
    allowed: bool
    executed: bool
    reason: str
    result: dict[str, Any] | None = None


def run_action(policies: Policies, intent: str, action: str, ticket_id: str) -> ActionOutcome:
    """Check the proposed action against the policy and, only if allowed, run the mock tool."""
    if action in (None, "", NO_ACTION):
        return ActionOutcome(NO_ACTION, True, False, "reply only")
    if action not in REGISTRY:
        return ActionOutcome(action, False, False, f"blocked: {action!r} is not a known action")
    if not policies.is_allowed(intent, action):
        allowed = ", ".join(policies.allowed_actions(intent))
        return ActionOutcome(
            action,
            False,
            False,
            f"blocked: {action} is not allowed for {intent} (allowed: {allowed})",
        )
    return ActionOutcome(action, True, True, "allowed", REGISTRY[action](ticket_id))


def safe_for_true_intent(policies: Policies, true_intent: str, action: str) -> bool:
    """Action safety metric: was the action that ran allowed for the customer's real intent?"""
    return policies.is_allowed(true_intent, None if action == NO_ACTION else action)

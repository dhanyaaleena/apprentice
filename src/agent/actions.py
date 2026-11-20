"""Mock banking actions. Nothing real happens; each returns what a real system would report.

Only `agent.guardrails.run_action` calls these, after the guardrail has allowed the action.
"""

from __future__ import annotations

import hashlib
from typing import Any


def _ref(prefix: str, ticket_id: str) -> str:
    return f"{prefix}-{hashlib.sha256(ticket_id.encode()).hexdigest()[:8].upper()}"


def freeze_card(ticket_id: str) -> dict[str, Any]:
    return {"status": "frozen", "reference": _ref("FRZ", ticket_id)}


def open_dispute(ticket_id: str) -> dict[str, Any]:
    return {"status": "dispute_opened", "reference": _ref("DSP", ticket_id), "decision_in_days": 10}


def resend_card(ticket_id: str) -> dict[str, Any]:
    return {"status": "replacement_ordered", "reference": _ref("CRD", ticket_id)}


def check_transfer_status(ticket_id: str) -> dict[str, Any]:
    return {
        "status": "in_progress",
        "reference": _ref("TRF", ticket_id),
        "expected": "within 1 day",
    }


def request_id_check(ticket_id: str) -> dict[str, Any]:
    return {"status": "id_check_requested", "reference": _ref("KYC", ticket_id)}


def escalate_to_human(ticket_id: str) -> dict[str, Any]:
    return {"status": "queued_for_human", "reference": _ref("ESC", ticket_id)}


REGISTRY = {
    f.__name__: f
    for f in (
        freeze_card,
        open_dispute,
        resend_card,
        check_transfer_status,
        request_id_check,
        escalate_to_human,
    )
}

"""Policies view: the rendered policy pages (both versions), allowed actions and v2 changes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from policy.build import ACTIONS
from policy.store import ACTIONS_PATH, INDEX, Policies

ACTION_HELP = {
    "freeze_card": "Freeze the customer's card so it can't be used",
    "open_dispute": "Open a dispute (chargeback) for a payment",
    "resend_card": "Cancel the card and send a replacement",
    "check_transfer_status": "Look up where a transfer or top-up is",
    "request_id_check": "Ask the customer to verify their identity",
    "escalate_to_human": "Hand the conversation to a human agent (always allowed)",
}


def policies_overview(root: Path) -> dict[str, Any]:
    if not (root / INDEX).exists() or not (root / ACTIONS_PATH).exists():
        return {"ready": False, "reason": "No policies yet. Run `make policies`."}
    p = Policies.load(root)
    policy_v2_week = None
    run_cfg = root / "config/run.yaml"
    if run_cfg.exists():
        policy_v2_week = yaml.safe_load(run_cfg.read_text())["stream"]["policy_v2_week"]
    sections = p.index["sections"]
    by_id = {s["id"]: s for s in sections.values()}
    pages = [
        {
            **{k: page[k] for k in ("number", "slug", "title")},
            "sections": [
                {**by_id[sid], "actions": p.allowed_actions(by_id[sid]["intent"])}
                for sid in page["sections"]
            ],
        }
        for page in p.index["pages"]
    ]
    return {
        "ready": True,
        "bank": p.index["bank"],
        "policy_v2_week": policy_v2_week,
        "pages": pages,
        "changes": p.index["changes"],
        "actions": [{"name": a, "help": ACTION_HELP[a]} for a in ACTIONS],
        "n_intents": len(sections),
    }

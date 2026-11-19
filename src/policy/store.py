"""Read the rendered policies: the section and allowed actions for an intent, by version."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from policy.build import ACTIONS

INDEX = Path("data/policies/index.json")
ACTIONS_PATH = Path("data/policy_actions.yaml")


@dataclass(frozen=True)
class Section:
    id: str
    intent: str
    heading: str
    page_title: str
    text: str
    version: str

    def citation(self) -> str:
        return f"[{self.id}]"


class Policies:
    def __init__(self, index: dict[str, Any], actions: dict[str, list[str]]):
        self.index = index
        self.actions = actions

    @classmethod
    def load(cls, root: Path = Path(".")) -> Policies:
        index = json.loads((root / INDEX).read_text())
        actions = yaml.safe_load((root / ACTIONS_PATH).read_text())
        return cls(index, actions)

    @staticmethod
    def version_for_week(week: int, policy_v2_week: int) -> str:
        return "v2" if week >= policy_v2_week else "v1"

    def section(self, intent: str, version: str) -> Section:
        s = self.index["sections"][intent]
        return Section(s["id"], intent, s["heading"], s["page_title"], s["text"][version], version)

    def allowed_actions(self, intent: str) -> list[str]:
        return list(self.actions[intent])

    def is_allowed(self, intent: str, action: str | None) -> bool:
        """Replying with no action is always allowed; any action must be listed for the intent."""
        if action in (None, "", "none"):
            return True
        return action in ACTIONS and action in self.actions.get(intent, [])

    @property
    def intents(self) -> list[str]:
        return sorted(self.index["sections"])

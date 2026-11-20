"""Load config/models.yaml: model IDs by role, and prices per 1M tokens."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_PATH = Path("config/models.yaml")


@dataclass(frozen=True)
class ModelPrice:
    input: float
    output: float
    cache_write: float
    cache_read: float
    fallbacks: str | None = None
    provider: str = "anthropic"  # anthropic | google


@dataclass(frozen=True)
class ModelsConfig:
    roles: dict[str, str]
    models: dict[str, ModelPrice]
    max_retries: int = 5
    timeout_seconds: float = 120.0
    cache_dir: Path = Path(".cache/llm")

    def model_for(self, role: str) -> str:
        try:
            return self.roles[role]
        except KeyError:
            raise KeyError(f"unknown role {role!r}; known roles: {sorted(self.roles)}") from None

    def price(self, model: str) -> ModelPrice:
        try:
            return self.models[model]
        except KeyError:
            raise KeyError(f"no price for model {model!r} in config/models.yaml") from None


def load_models_config(path: Path | str = DEFAULT_PATH) -> ModelsConfig:
    raw = yaml.safe_load(Path(path).read_text())
    models = {name: ModelPrice(**spec) for name, spec in raw["models"].items()}
    roles = dict(raw["roles"])
    for role, model in roles.items():
        if model not in models:
            raise ValueError(f"role {role!r} uses {model!r}, which has no price entry")
    if roles.get("judge") == roles.get("agent"):
        raise ValueError("the judge model must differ from the agent model (PLAN.md)")
    client = raw.get("client", {})
    return ModelsConfig(
        roles=roles,
        models=models,
        max_retries=int(client.get("max_retries", 5)),
        timeout_seconds=float(client.get("timeout_seconds", 120)),
        cache_dir=Path(client.get("cache_dir", ".cache/llm")),
    )

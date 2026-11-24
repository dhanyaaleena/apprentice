"""Build the agent the same way for every run, so prompts (and the response cache) are shared.

The intent catalog always excludes the canary tickets, so classification prompts are byte-for-byte
identical across dev, calibration and eval runs.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from agent.batch import use_agent_model
from agent.calibration import CALIBRATION_DIR, IsotonicCalibrator, calibration_name
from agent.catalog import build_catalog
from agent.classify_llm import PROMPT_VERSION as CLASSIFY_PROMPT
from agent.classify_llm import IntentClassifier
from agent.pipeline import Agent
from agent.reply import ReplyWriter
from llm.client import LLMClient
from policy.store import Policies
from sim.banking77 import Ticket, load_all

SPLITS = Path("data/splits/splits.json")
RUN_CONFIG = Path("config/run.yaml")


def run_budget() -> float | None:
    """Per-run spending limit: BUDGET_USD if set, else config/run.yaml (None means no limit)."""
    env = os.environ.get("BUDGET_USD", "").strip()
    if env:
        return float(env)
    cfg = yaml.safe_load(RUN_CONFIG.read_text()) if RUN_CONFIG.exists() else {}
    value = (cfg.get("budget") or {}).get("per_run_usd")
    return float(value) if value is not None else None


@dataclass
class Setup:
    client: LLMClient
    agent: Agent
    splits: dict[str, Any]
    tickets: dict[str, Ticket]
    model: str
    calibration: str  # file name used, or "" if none


def build(
    run_id: str,
    *,
    replies: bool,
    agent_model: str | None = None,
    calibrate: bool = True,
) -> Setup:
    """Build the agent. The run's spending limit comes from config/run.yaml, or BUDGET_USD."""
    splits = json.loads(SPLITS.read_text())
    tickets = load_all()
    policies = Policies.load()
    catalog = build_catalog(policies, splits, tickets, exclude=set(splits["canary"]))
    client = LLMClient.from_config(run_id=run_id, budget_usd=run_budget())
    use_agent_model(client, agent_model)
    model = client.config.model_for("agent")
    calibrator, cal_name = None, ""
    name = calibration_name(CLASSIFY_PROMPT, model)
    if calibrate and (CALIBRATION_DIR / f"{name}.json").exists():
        calibrator, cal_name = IsotonicCalibrator.load(name), name
    agent = Agent(
        IntentClassifier(client, catalog),
        ReplyWriter(client) if replies else None,
        policies,
        calibrator,
        # replies for tickets the slow loop's router keeps away from the large model (Day 19)
        cheap_writer=ReplyWriter(client, role="cheap_reply") if replies else None,
    )
    return Setup(client, agent, splits, tickets, model, cal_name)

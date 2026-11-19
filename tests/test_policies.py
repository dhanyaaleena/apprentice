"""Day 3 acceptance: every one of the 77 intents maps to a policy section and allowed actions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from policy.build import ACTIONS, ALWAYS_ALLOWED, VERSIONS, build, render_page
from policy.store import Policies

REPO = Path(__file__).resolve().parents[1]
SOURCE = yaml.safe_load((REPO / "data/policies/source.yaml").read_text())


def banking77_intents() -> set[str]:
    """The 77 intents, from the committed splits and the raw data if present, else the index."""
    raw = REPO / "data/raw/banking77/train.csv"
    if raw.exists():
        import csv

        with raw.open(newline="") as f:
            return {r["category"] for r in csv.DictReader(f)}
    splits = json.loads((REPO / "data/splits/splits.json").read_text())
    pytest.skip(f"run `make data` to check against the real intents ({len(splits['dev'])} dev)")


def test_every_intent_has_a_section_and_an_action():
    intents = banking77_intents()
    assert len(intents) == 77
    policies = Policies.load(REPO)
    assert set(policies.intents) == intents
    for intent in intents:
        for version in VERSIONS:
            section = policies.section(intent, version)
            assert section.text and "{" not in section.text, f"{intent} {version} not rendered"
        actions = policies.allowed_actions(intent)
        assert actions and set(actions) <= set(ACTIONS), intent


def test_rendered_files_are_up_to_date():
    """The committed rendered files match what source.yaml produces now."""
    policy = build(SOURCE)
    committed = json.loads((REPO / "data/policies/index.json").read_text())
    assert committed["sections"] == json.loads(json.dumps(policy["sections"]))
    on_disk = yaml.safe_load((REPO / "data/policy_actions.yaml").read_text())
    assert on_disk == policy["actions"]
    for version in VERSIONS:
        for page in policy["pages"]:
            path = REPO / f"data/policies/{version}/{page['number']:02d}-{page['slug']}.md"
            assert path.read_text() == render_page(policy["bank"], page, version), path


def test_v2_differs_only_where_values_change():
    policy = build(SOURCE)
    changed_values = {c["value"] for c in policy["changes"]}
    assert changed_values, "v2 must change some fees or limits"
    for s in policy["sections"].values():
        assert s["changed_in_v2"] == bool(changed_values & set(s["values"])), s["id"]


def test_action_guardrail():
    policies = Policies.load(REPO)
    assert policies.is_allowed("lost_or_stolen_card", "freeze_card")
    assert policies.is_allowed("age_limit", None)  # replying only is always fine
    assert policies.is_allowed("age_limit", ALWAYS_ALLOWED)
    assert not policies.is_allowed("age_limit", "freeze_card")
    assert not policies.is_allowed("card_arrival", "delete_account")  # not a real action


def test_version_for_week():
    assert Policies.version_for_week(5, policy_v2_week=6) == "v1"
    assert Policies.version_for_week(6, policy_v2_week=6) == "v2"


def test_build_rejects_mistakes():
    def bad(**changes):
        src = json.loads(json.dumps(SOURCE))
        sec = src["pages"][0]["sections"][0]
        sec.update(changes)
        return src

    with pytest.raises(ValueError, match="unknown placeholders"):
        build(bad(text="costs {no_such_value}"))
    with pytest.raises(ValueError, match="unknown actions"):
        build(bad(actions=["launch_rocket"]))
    dup = json.loads(json.dumps(SOURCE))
    dup["pages"][1]["sections"].append(dict(dup["pages"][0]["sections"][0]))
    with pytest.raises(ValueError, match="two policy sections"):
        build(dup)


def test_dashboard_policies_view(tmp_path: Path):
    from ui.policies import policies_overview

    assert policies_overview(tmp_path)["ready"] is False
    view = policies_overview(REPO)
    assert view["ready"] and view["n_intents"] == 77 and view["policy_v2_week"] == 6
    sections = [s for page in view["pages"] for s in page["sections"]]
    assert len(sections) == 77 and all(s["actions"] for s in sections)
    assert {a["name"] for a in view["actions"]} == set(ACTIONS)

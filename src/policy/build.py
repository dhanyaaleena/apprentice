"""Render the policy docs from data/policies/source.yaml.

    make policies

Writes, for each version (v1, v2): data/policies/<v>/<NN>-<slug>.md. Also writes
data/policies/index.json (every section, both versions, for the agent and the dashboard),
data/policy_actions.yaml (allowed actions per intent) and data/policies/CHANGES.md (what v2
changes). Every section gets a citable id like "P4.2" (page 4, section 2).
"""

from __future__ import annotations

import json
from pathlib import Path
from string import Formatter
from typing import Any

import yaml

ACTIONS = (
    "freeze_card",
    "open_dispute",
    "resend_card",
    "check_transfer_status",
    "request_id_check",
    "escalate_to_human",
)
ALWAYS_ALLOWED = "escalate_to_human"
VERSIONS = ("v1", "v2")

SOURCE = Path("data/policies/source.yaml")
OUT_DIR = Path("data/policies")
ACTIONS_PATH = Path("data/policy_actions.yaml")


def _section_order(section_id: str) -> tuple[int, int]:
    page, sec = section_id.removeprefix("P").split(".")
    return int(page), int(sec)


def _fields(text: str) -> set[str]:
    return {name for _, name, _, _ in Formatter().parse(text) if name}


def build(source: dict[str, Any]) -> dict[str, Any]:
    """The full policy set as data: pages, sections (both versions), actions and changes."""
    values = source["values"]
    for name, pair in values.items():
        if not (isinstance(pair, list) and len(pair) == len(VERSIONS)):
            raise ValueError(f"value {name!r} needs one entry per version {VERSIONS}")
    pages, sections, actions = [], {}, {}
    used: set[str] = set()
    for p_num, page in enumerate(source["pages"], start=1):
        page_sections = []
        for s_num, sec in enumerate(page["sections"], start=1):
            intent = sec["intent"]
            if intent in sections:
                raise ValueError(f"intent {intent!r} has two policy sections")
            text = " ".join(sec["text"].split())
            missing = _fields(text) - values.keys()
            if missing:
                raise ValueError(f"{intent}: unknown placeholders {sorted(missing)}")
            used |= _fields(text)
            bad = set(sec["actions"]) - set(ACTIONS)
            if bad:
                raise ValueError(f"{intent}: unknown actions {sorted(bad)}")
            rendered = {
                v: text.format(**{k: pair[i] for k, pair in values.items()})
                for i, v in enumerate(VERSIONS)
            }
            section = {
                "id": f"P{p_num}.{s_num}",
                "intent": intent,
                "page": page["slug"],
                "page_title": page["title"],
                "heading": sec["heading"],
                "text": rendered,
                "changed_in_v2": rendered["v1"] != rendered["v2"],
                "values": sorted(_fields(text)),
            }
            sections[intent] = section
            page_sections.append(section)
            actions[intent] = sorted(set(sec["actions"]) | {ALWAYS_ALLOWED})
        pages.append(
            {
                "number": p_num,
                "slug": page["slug"],
                "title": page["title"],
                "sections": page_sections,
            }
        )
    unused = values.keys() - used
    if unused:
        raise ValueError(f"values never used in any section: {sorted(unused)}")
    changes = [
        {
            "value": k,
            "v1": pair[0],
            "v2": pair[1],
            "sections": sorted(
                (s["id"] for s in sections.values() if k in s["values"]), key=_section_order
            ),
        }
        for k, pair in values.items()
        if pair[0] != pair[1]
    ]
    return {
        "bank": source["bank"],
        "pages": pages,
        "sections": sections,
        "actions": actions,
        "changes": changes,
    }


def render_page(bank: str, page: dict[str, Any], version: str) -> str:
    lines = [f"# {page['number']}. {page['title']}", "", f"{bank} policy, {version}.", ""]
    for s in page["sections"]:
        lines += [f"## {s['id']} {s['heading']}", "", s["text"][version], ""]
    return "\n".join(lines)


def render_changes(policy: dict[str, Any]) -> str:
    lines = [
        "# What changes in policy v2",
        "",
        "v2 takes effect from stream week 6. Replies after that must follow the new values.",
        "",
        "| Value | v1 | v2 | Sections |",
        "| --- | --- | --- | --- |",
    ]
    for c in policy["changes"]:
        lines.append(f"| {c['value']} | {c['v1']} | {c['v2']} | {', '.join(c['sections'])} |")
    return "\n".join(lines) + "\n"


def write(
    policy: dict[str, Any], out_dir: Path = OUT_DIR, actions_path: Path = ACTIONS_PATH
) -> None:
    for version in VERSIONS:
        vdir = out_dir / version
        vdir.mkdir(parents=True, exist_ok=True)
        for old in vdir.glob("*.md"):
            old.unlink()
        for page in policy["pages"]:
            (vdir / f"{page['number']:02d}-{page['slug']}.md").write_text(
                render_page(policy["bank"], page, version)
            )
    index = {k: policy[k] for k in ("bank", "sections", "changes")}
    index["pages"] = [
        {
            "number": p["number"],
            "slug": p["slug"],
            "title": p["title"],
            "sections": [s["id"] for s in p["sections"]],
        }
        for p in policy["pages"]
    ]
    (out_dir / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    (out_dir / "CHANGES.md").write_text(render_changes(policy))
    header = (
        "# Allowed actions per intent. Generated from data/policies/source.yaml\n"
        "# by `make policies`; edit the source, not this file.\n"
        "# Replying without an action is always allowed; anything not listed is blocked.\n"
    )
    actions_path.write_text(header + yaml.safe_dump(policy["actions"], sort_keys=True))


def main() -> int:
    source = yaml.safe_load(SOURCE.read_text())
    policy = build(source)
    write(policy)
    n_sections = len(policy["sections"])
    print(f"wrote {len(policy['pages'])} pages x {len(VERSIONS)} versions, {n_sections} sections")
    print(
        f"v2 changes {len(policy['changes'])} values: "
        + ", ".join(c["value"] for c in policy["changes"])
    )
    print(f"changed sections: {sum(s['changed_in_v2'] for s in policy['sections'].values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

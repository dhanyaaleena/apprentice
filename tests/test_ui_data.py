from __future__ import annotations

from pathlib import Path

import pytest

from llm.store import CallStore
from ui.data import (
    call_detail,
    dashboard_state,
    parse_plan,
    search_calls,
    storage_info,
    summarize_costs,
)

REPO = Path(__file__).resolve().parents[1]


def add_call(
    store: CallStore,
    ts: float,
    cost: float,
    cached: bool,
    run_id: str = "a",
    model: str = "m",
    role: str = "agent",
) -> int:
    return store.insert(
        {
            "ts": ts,
            "run_id": run_id,
            "role": role,
            "model": model,
            "requested_model": model,
            "stop_reason": "end_turn",
            "input_tokens": 100,
            "output_tokens": 10,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cost_usd": cost,
            "latency_s": 1.0,
            "cached": int(cached),
            "request_hash": "h",
            "prompt_preview": "q",
            "reply_preview": "a",
            "request_json": '{"messages": []}',
            "response_json": "{}",
        }
    )


def test_totals_separate_spent_from_list_cost(tmp_path: Path):
    store = CallStore(tmp_path / "calls.db")
    add_call(store, 1, 0.01, False)
    add_call(store, 2, 0.01, True)
    add_call(store, 3, 0.02, False, run_id="b", model="n", role="judge")
    s = summarize_costs(tmp_path / "calls.db")
    t = s["totals"]
    assert (t["calls"], t["api_calls"], t["cache_hits"]) == (3, 2, 1)
    assert t["spent_usd"] == pytest.approx(0.03)
    assert t["cost_usd"] == pytest.approx(0.04)
    assert t["cache_hit_rate"] == pytest.approx(1 / 3)
    assert {r["run_id"] for r in s["by_run"]} == {"a", "b"}
    assert s["by_model"][0]["model"] == "n"  # sorted by money spent


def test_timeline_is_cumulative_and_skips_cache_hits(tmp_path: Path):
    store = CallStore(tmp_path / "calls.db")
    add_call(store, 1, 0.01, False)
    add_call(store, 2, 0.01, True)
    add_call(store, 3, 0.02, False)
    points = summarize_costs(tmp_path / "calls.db")["timeline"]
    assert [p["spent_usd"] for p in points] == pytest.approx([0.03])  # one 10-minute bucket
    per_second = CallStore(tmp_path / "calls.db").timeline(bucket_s=1)
    assert [p["spent_usd"] for p in per_second] == pytest.approx([0.01, 0.03])


def test_recent_is_newest_first_and_detail_has_request(tmp_path: Path):
    store = CallStore(tmp_path / "calls.db")
    add_call(store, 1, 0.01, False)
    newest = add_call(store, 5, 0.01, False)
    recent = summarize_costs(tmp_path / "calls.db")["recent"]
    assert recent[0]["id"] == newest
    assert call_detail(tmp_path / "calls.db", newest)["request"] == {"messages": []}
    assert call_detail(tmp_path / "calls.db", 999) is None


def test_no_database_is_empty(tmp_path: Path):
    s = summarize_costs(tmp_path / "missing.db")
    assert s["totals"]["calls"] == 0 and s["timeline"] == [] and s["recent"] == []
    assert not (tmp_path / "missing.db").exists()  # reading never creates it


PLAN = """\
## Day by day

**Phase 1: foundation (days 1-2)**

**Day 1: repo**

- [x] uv and ruff
- [x] client

Done when: it works.

**Day 2: data**

- [ ] load data

**Phase 2: more (day 3)**

**Day 3: things**

- [ ] a
- [X] b

## Write-up and handoff
"""


def test_parse_plan(tmp_path: Path):
    path = tmp_path / "PLAN.md"
    path.write_text(PLAN)
    p = parse_plan(path)
    assert [ph["name"] for ph in p["phases"]] == ["foundation", "more"]
    assert (p["items_done"], p["items_total"]) == (3, 5)
    assert p["current_day"] == 2
    day1 = p["phases"][0]["day_list"][0]
    assert day1["complete"] and day1["done_when"] == "it works."


def test_real_plan_has_28_days():
    p = parse_plan(REPO / "PLAN.md")
    days = [d["number"] for ph in p["phases"] for d in ph["day_list"]]
    assert days == list(range(1, 29))
    assert len(p["phases"]) == 6


def test_dashboard_state_shape(tmp_path: Path):
    s = dashboard_state(tmp_path)
    assert set(s) == {"costs", "plan"}


def test_search_filters_by_run_and_text_and_pages(tmp_path: Path):
    store = CallStore(tmp_path / "calls.db")
    for i in range(5):
        add_call(store, i, 0.01, False, run_id="a" if i < 3 else "b")
    store.insert({**_row(10), "prompt_preview": "lost card", "run_id": "b"})
    db = tmp_path / "calls.db"
    assert search_calls(db)["total"] == 6
    assert search_calls(db, run_id="a")["total"] == 3
    hit = search_calls(db, query="lost")
    assert hit["total"] == 1 and hit["rows"][0]["prompt_preview"] == "lost card"
    page = search_calls(db, offset=4, limit=4)
    assert len(page["rows"]) == 2 and page["total"] == 6


def test_search_without_database(tmp_path: Path):
    assert search_calls(tmp_path / "missing.db")["rows"] == []


def test_storage_info_reports_locations_and_counts(tmp_path: Path):
    store = CallStore(tmp_path / "runs" / "calls.db")
    add_call(store, 1, 0.01, False, run_id="smoke")
    cache = tmp_path / ".cache" / "llm" / "ab"
    cache.mkdir(parents=True)
    (cache / "ab12.json").write_text("{}")
    info = storage_info(tmp_path)
    assert info["database"]["path"] == "runs/calls.db"
    assert info["database"]["rows"] == 1 and info["database"]["run_ids"] == ["smoke"]
    assert info["database"]["bytes"] > 0
    assert (info["cache"]["path"], info["cache"]["files"]) == (".cache/llm", 1)
    assert any(c["name"] == "request_json" for c in info["columns"])


def _row(ts: float) -> dict:
    return {
        "ts": ts,
        "run_id": "a",
        "role": "agent",
        "model": "m",
        "requested_model": "m",
        "stop_reason": "end_turn",
        "input_tokens": 1,
        "output_tokens": 1,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "cost_usd": 0.0,
        "latency_s": 0.1,
        "cached": 0,
        "request_hash": "h",
        "prompt_preview": "q",
        "reply_preview": "a",
        "request_json": "{}",
        "response_json": "{}",
    }


def test_simulation_weeks_show_memory_used_and_gate_results(tmp_path):
    import json as _json

    from memory.store import MemoryStore
    from ui.simulation import simulation_overview

    run = tmp_path / "runs" / "sim-fast-x"
    store = MemoryStore(run / "memory")
    store.live()
    v1 = store.create(examples=[{"ticket_id": "t", "message": "m", "intent": "a"}], parent=0)
    log = [
        {"candidate": 1, "accepted": True, "week": 1},
        {"candidate": 2, "accepted": False, "week": 2},
    ]
    (run / "memory" / "gate_log.jsonl").write_text("".join(_json.dumps(g) + "\n" for g in log))
    weeks = [{"week": w, "tickets": 10, "accuracy": 0.8} for w in (1, 2, 3)]
    (run / "weeks.json").write_text(_json.dumps({"run_id": "sim-fast-x", "weeks": weeks}))
    got = simulation_overview(tmp_path)["runs"][0]["weeks"]
    assert got[0]["memory"] == {
        "version": 0,
        "examples": 0,
        "rules": 0,
        "accepted": 1,
        "rejected": 0,
    }
    assert got[1]["memory"]["version"] == v1.version and got[1]["memory"]["examples"] == 1
    assert got[1]["memory"]["rejected"] == 1 and got[2]["memory"]["version"] == 1

"""Weekly training sets: sources, the 0.90 cut, reviewer labels winning, a stable calibration
holdout, the ablation variant, and write-once hashing."""

from __future__ import annotations

from pathlib import Path

import pytest

from small_model.dataset import (
    ChangedTrainingSet,
    TrainSetStore,
    build_rows,
    build_week,
    in_holdout,
    label_counts,
    read,
    rows_hash,
)


def trace(tid: str, week: int, top: str, score: float, gold: str | None = None) -> dict:
    return {
        "ticket_id": tid,
        "message": f"msg {tid}",
        "top_intent": top,
        "week": week,
        "calibrated_score": score,
        "gold_intent": gold or top,
        "error": None,
    }


TRACES = [
    trace("a", 1, "card_arrival", 0.95),
    trace("b", 1, "card_arrival", 0.50),  # unsure: no model label
    trace("c", 1, "age_limit", 0.97),  # reviewed below: the reviewer wins
    trace("d", 2, "pin_blocked", 0.92, gold="change_pin"),  # confident but wrong
    trace("e", 2, "pin_blocked", 0.30),
]
LABELS = [
    {"ticket_id": "b", "reviewer_intent": "card_delivery_estimate", "week": 1},
    {"ticket_id": "c", "reviewer_intent": "country_support", "week": 1},
    {"ticket_id": "e", "reviewer_intent": "pin_blocked", "week": 2},
]


def test_sources_cut_and_reviewer_wins():
    rows = {r["ticket_id"]: r for r in build_rows(TRACES, LABELS, holdout_rate=0.0)}
    assert set(rows) == {"a", "b", "c", "d", "e"}
    assert rows["a"]["source"] == "model" and rows["a"]["confidence"] == 0.95
    assert rows["b"]["source"] == "reviewer" and rows["b"]["label"] == "card_delivery_estimate"
    assert rows["c"]["label"] == "country_support"  # not the model's age_limit
    assert "gold_intent" not in rows["a"]  # the true intent never goes in the file
    only = build_rows(TRACES, LABELS, variant="reviewer_only", holdout_rate=0.0)
    assert {r["source"] for r in only} == {"reviewer"} and len(only) == 3


def test_holdout_is_stable_and_only_reviewer_labels():
    ids = [f"t{i}" for i in range(2000)]
    share = sum(in_holdout(t, 0.2) for t in ids) / len(ids)
    assert 0.17 < share < 0.23
    assert [in_holdout(t, 0.2) for t in ids] == [in_holdout(t, 0.2) for t in ids]
    traces = [trace(t, 1, "card_arrival", 0.99) for t in ids[:300]]
    labels = [{"ticket_id": t, "reviewer_intent": "x", "week": 1} for t in ids[300:600]]
    traces += [trace(t, 1, "card_arrival", 0.5) for t in ids[300:600]]
    rows = build_rows(traces, labels)
    assert all(r["source"] == "reviewer" for r in rows if r["split"] == "calib")
    assert any(r["split"] == "calib" for r in rows)


def test_weeks_grow_and_counts(tmp_path: Path):
    store = TrainSetStore(tmp_path / "calls.db")
    w1 = build_week(tmp_path, "run", 1, TRACES, LABELS, holdout_rate=0.0, store=store)
    w2 = build_week(tmp_path, "run", 2, TRACES, LABELS, holdout_rate=0.0, store=store)
    assert w1.stats["rows"] == 3 and w2.stats["rows"] == 5
    assert w2.stats["new_this_week"] == 2 and w2.stats["model"] == 2
    assert w2.stats["model_label_accuracy"] == 0.5 and w2.stats["model_label_wrong"] == 1
    assert w1.sha256 != w2.sha256
    saved = store.sets("run")
    assert [(s["week"], s["variant"]) for s in saved] == [(1, "full"), (2, "full")]
    assert saved[1]["stats"]["rows"] == 5


def test_write_once(tmp_path: Path):
    first = build_week(tmp_path, "run", 2, TRACES, LABELS)
    again = build_week(tmp_path, "run", 2, TRACES, LABELS)
    assert first.written and not again.written and first.sha256 == again.sha256
    assert rows_hash(read(tmp_path / first.path)) == first.sha256
    changed = LABELS + [{"ticket_id": "a", "reviewer_intent": "age_limit", "week": 1}]
    with pytest.raises(ChangedTrainingSet):
        build_week(tmp_path, "run", 2, TRACES, changed)


def test_label_counts():
    rows = build_rows(TRACES, LABELS, holdout_rate=0.0)
    counts = {c["intent"]: c for c in label_counts(rows)}
    assert counts["card_arrival"] == {"intent": "card_arrival", "reviewer": 0, "model": 1}
    assert counts["pin_blocked"]["reviewer"] == 1 and counts["pin_blocked"]["model"] == 1


def test_dashboard_view(tmp_path: Path):
    from agent.trace import TraceStore
    from ui.small_model_view import train_sets_overview

    db = tmp_path / "runs" / "calls.db"
    db.parent.mkdir()
    assert train_sets_overview(tmp_path)["run"] is None
    traces = TraceStore(db)
    for t in TRACES:
        traces.write(
            {
                "run_id": "run",
                "ticket_id": t["ticket_id"],
                "split": "stream",
                "message": t["message"],
                "gold_intent": t["gold_intent"],
                "top_intent": t["top_intent"],
                "top_score": t["calibrated_score"],
                "week": t["week"],
                "guesses": [],
                "correct": 1,
                "in_top3": 1,
            }
        )
    store = TrainSetStore(db)
    for w in (1, 2):
        build_week(tmp_path, "run", w, TRACES, LABELS, holdout_rate=0.0, store=store)
    d = train_sets_overview(tmp_path, "run")
    assert d["run"] == "run" and [w["week"] for w in d["weeks"]] == [1, 2]
    det = d["detail"]
    assert det["week"] == 2 and not det["missing_file"]
    assert [(r["ticket_id"], r["label"], r["true_intent"]) for r in det["model_wrong"]] == [
        ("d", "pin_blocked", "change_pin")
    ]
    assert train_sets_overview(tmp_path, "run", week=1)["detail"]["week"] == 1


def test_small_model_answers_are_never_used_as_labels():
    routed = dict(trace("s1", 1, "card_arrival", 0.99), route="small")
    by_haiku = dict(trace("h1", 1, "card_arrival", 0.99), route="large")
    rows = {r["ticket_id"] for r in build_rows([routed, by_haiku], [], holdout_rate=0.0)}
    assert rows == {"h1"}  # the small model can't teach itself

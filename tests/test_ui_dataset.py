from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from sim.banking77 import RAW_DIR, Ticket
from sim.splits import build_splits
from ui.dataset import browse_tickets, dataset_overview

CFG = {
    "stream": {
        "shuffle_seed": 42,
        "weeks": 4,
        "tickets_per_week": 40,
        "dev_size": 40,
        "drift_intents": 2,
        "drift_intents_week": 3,
        "policy_v2_week": 4,
    },
    "eval": {"weekly_sample": 20, "canary_size": 10},
}


def make_project(root: Path, with_text: bool = True) -> dict:
    train = [Ticket(f"train-{i:05d}", f"card msg {i}", f"intent_{i % 8}") for i in range(200)]
    test = [Ticket(f"test-{i:05d}", f"q {i}", f"intent_{i % 8}") for i in range(50)]
    splits = build_splits(train, test, CFG)
    (root / "data/splits").mkdir(parents=True)
    (root / "data/splits/splits.json").write_text(json.dumps(splits))
    if with_text:
        raw = root / RAW_DIR
        raw.mkdir(parents=True)
        for name, rows in (("train.csv", train), ("test.csv", test)):
            with (raw / name).open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["text", "category"])
                w.writerows([t.text, t.intent] for t in rows)
    return splits


@pytest.fixture(autouse=True)
def small_dataset(monkeypatch):
    monkeypatch.setattr("sim.banking77.EXPECTED_ROWS", {"train": 200, "test": 50})


def test_no_splits_yet(tmp_path: Path):
    d = dataset_overview(tmp_path)
    assert d["ready"] is False and "make splits" in d["reason"]


def test_overview_without_text_still_shows_sizes(tmp_path: Path):
    make_project(tmp_path, with_text=False)
    d = dataset_overview(tmp_path)
    assert d["ready"] and not d["has_text"] and "make data" in d["reason"]
    assert d["sizes"]["stream"] == 160 and "weeks" not in d


def test_overview_weeks_and_heatmap(tmp_path: Path):
    splits = make_project(tmp_path)
    d = dataset_overview(tmp_path)
    assert [w["drift_tickets"] == 0 for w in d["weeks"]] == [True, True, False, False]
    assert d["n_intents"] == 8
    assert d["intents"][0]["drift"] and d["intents"][1]["drift"]  # drift intents listed first
    weekly_total = sum(sum(r["counts"][:4]) for r in d["intents"])
    assert weekly_total == 160
    assert set(d["drift_intents"]) == set(splits["drift_intents"])


def test_browse_filters_and_pages(tmp_path: Path):
    splits = make_project(tmp_path)
    week1 = browse_tickets(tmp_path, split="week1", limit=15)
    assert week1["total"] == 40 and len(week1["rows"]) == 15
    drift = splits["drift_intents"][0]
    late = browse_tickets(tmp_path, split="week3", intent=drift)
    assert late["total"] > 0 and all(r["drift"] and r["intent"] == drift for r in late["rows"])
    assert browse_tickets(tmp_path, split="week1", intent=drift)["total"] == 0
    assert browse_tickets(tmp_path, split="canary")["total"] == 10
    assert browse_tickets(tmp_path, split="dev", query="nothing like this")["total"] == 0
    with pytest.raises(ValueError):
        browse_tickets(tmp_path, split="week99")

"""Fine-tuning studies: nested deterministic subsets with true labels, and the written finding."""

from __future__ import annotations

import json
from pathlib import Path

import small_model.study as study

REPO = Path(__file__).resolve().parents[1]
SPLITS = json.loads((REPO / "data/splits/splits.json").read_text())


class T:
    def __init__(self, tid):
        self.text, self.intent = f"text {tid}", f"intent_{tid[-1]}"


TICKETS = {t: T(t) for w in SPLITS["stream_weeks"].values() for t in w}


def test_subsets_are_nested_deterministic_and_stream_only():
    a = study.subsets(SPLITS, TICKETS, [100, 400], seed=0)
    b = study.subsets(SPLITS, TICKETS, [100, 400], seed=0)
    ids = {n: {r["ticket_id"] for r in rows} for n, rows in a.items()}
    assert a == b and len(ids[100]) == 100 and ids[100] <= ids[400]
    held_out = set(SPLITS["dev"]) | set(SPLITS["eval_weekly"])
    assert not ids[400] & held_out
    row = a[100][0]
    assert row["split"] == "train" and row["label"] == TICKETS[row["ticket_id"]].intent
    assert study.subsets(SPLITS, TICKETS, [100], seed=1)[100] != a[100]


def test_findings_name_the_crossover(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "ROOT", tmp_path)
    job = {"train_seconds": 10.0, "gpu": "T4"}
    hp = {"model": "m", "epochs": 1, "lr": 1e-5, "batch_size": 8}
    res = [
        (500, job, {"accuracy": 0.8, "tickets": 10}, {"accuracy": 0.6}),
        (2000, job, {"accuracy": 0.85, "tickets": 10}, {"accuracy": 0.9}),
    ]
    assert study.write_findings("learning_curve", res, {"hyperparameters": hp}) == 0
    doc = (tmp_path / "docs/decisions/finetune-study-learning-curve.md").read_text()
    assert "overtakes the baseline from about 2,000" in doc and "+5.0 points" in doc
    res[1] = (2000, job, {"accuracy": 0.95, "tickets": 10}, {"accuracy": 0.9})
    study.write_findings("learning_curve", res, {"hyperparameters": hp})
    doc = (tmp_path / "docs/decisions/finetune-study-learning-curve.md").read_text()
    assert "never overtakes" in doc

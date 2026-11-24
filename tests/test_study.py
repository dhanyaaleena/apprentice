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


def test_dashboard_lists_study_points(tmp_path):
    from small_model.registry import ModelRegistry
    from ui.small_model_view import studies_overview

    db = tmp_path / "runs" / "calls.db"
    db.parent.mkdir()
    reg = ModelRegistry(db)
    for kind, acc in (("baseline", 0.8), ("finetune", 0.9)):
        reg.save(
            run_id="study-learning_curve",
            week=500,
            variant="true_labels",
            kind=kind,
            path="p",
            sha256="h",
            train_set_sha256="t",
            training={"train_seconds": 5},
            metrics={"accuracy": acc, "eval_set": "dev"},
        )
    reg.save(
        run_id="sim-x",
        week=1,
        variant="full",
        kind="baseline",
        path="p",
        sha256="h",
        train_set_sha256="t",
        training={},
        metrics={"accuracy": 0.5},
    )
    doc = tmp_path / "docs/decisions/finetune-study-learning-curve.md"
    doc.parent.mkdir(parents=True)
    doc.write_text("# x\n\n**Finding:** ModernBERT wins.\n")
    (s,) = studies_overview(tmp_path, db)
    assert s["name"] == "learning_curve" and s["finding"] == "ModernBERT wins."
    assert [(p["kind"], p["accuracy"]) for p in s["points"]] == [
        ("baseline", 0.8),
        ("finetune", 0.9),
    ]


def test_weekly_jobs_expand_configs_and_weeks():
    st = {
        "weeks": [2, 8],
        "recipe": {"min_steps": 1000, "label_smoothing": 0.1},
        "configs": [
            {"name": "a", "model": "m1", "lr": 5e-5},
            {"name": "b", "model": "m2", "lr": 8e-5, "label_smoothing": 0.0, "weeks": [8]},
        ],
    }
    jobs = study.weekly_jobs(st)
    assert [j["id"] for j in jobs] == ["a_week2", "a_week8", "b_week8"]
    assert jobs[0]["hp"] == {"min_steps": 1000, "label_smoothing": 0.1, "model": "m1", "lr": 5e-5}
    assert (
        jobs[2]["hp"]["label_smoothing"] == 0.0 and jobs[2]["train_file"] == "train_week8.parquet"
    )
    assert all(j["infer_sets"] == ["dev"] for j in jobs)


def test_dashboard_study_points_carry_variant_and_safety(tmp_path):
    from small_model.registry import ModelRegistry
    from ui.small_model_view import studies_overview

    db = tmp_path / "runs" / "calls.db"
    db.parent.mkdir()
    ModelRegistry(db).save(
        run_id="study-backbones",
        week=2,
        variant="bge-base",
        kind="finetune",
        path="p",
        sha256="h",
        train_set_sha256="t",
        training={"best_epoch": 9, "epochs": 24, "train_seconds": 100},
        metrics={"accuracy": 0.8, "unseen_confident": 3, "unseen_tickets": 200},
    )
    (s,) = studies_overview(tmp_path, db)
    (pt,) = s["points"]
    assert (pt["variant"], pt["best_epoch"], pt["epochs"], pt["unseen_confident"]) == (
        "bge-base",
        9,
        24,
        3,
    )


def test_mix_jobs_point_at_one_file_per_data_mix():
    st = {
        "week": 8,
        "recipe": {"min_steps": 2500},
        "configs": [
            {"name": "a", "model": "m", "lr": 5e-5, "data": "both"},
            {"name": "b", "model": "m2", "lr": 5e-5, "data": "base"},
        ],
    }
    jobs = study.mix_jobs(st)
    assert [(j["id"], j["train_file"], j["meta"]["data"]) for j in jobs] == [
        ("a", "mix_both.parquet", "both"),
        ("b", "mix_base.parquet", "base"),
    ]
    assert jobs[0]["hp"] == {"min_steps": 2500, "model": "m", "lr": 5e-5}


def test_final_jobs_cover_every_week_plus_extra_seeds():
    st = {
        "weeks": [1, 2, 8],
        "extra_seeds": [1, 2],
        "recipe": {"min_steps": 2500},
        "model": {"model": "mpnet", "lr": 5e-5, "pooling": "mean"},
    }
    jobs = study.final_jobs(st)
    assert [j["id"] for j in jobs] == ["week1", "week2", "week8", "week8_seed1", "week8_seed2"]
    assert all(j["infer_sets"] is None for j in jobs)  # every stream, eval and dev ticket
    assert jobs[4]["hp"]["seed"] == 2 and jobs[4]["train_file"] == "final_week8.parquet"
    assert jobs[0]["hp"] == {
        "min_steps": 2500,
        "model": "mpnet",
        "lr": 5e-5,
        "pooling": "mean",
        "seed": 0,
    }

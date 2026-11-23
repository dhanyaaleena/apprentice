"""Every metric in PLAN.md's table, per week, computed only from records on disk.

Sources: stream traces (`traces`), the weekly exam (`weekly_eval`), reviewer labels
(`review_labels`), judge grades (`reply_grades`). Learning-health metrics belong to the learning
arms and are empty for arm A. Coverage is the share handled by the small model (0 for A and B).

    make report                 # newest simulation run
    make report RUN=sim-...     # a specific run; writes runs/<run>/report.md and weekly.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from agent.trace import TraceStore
from eval.judge import GradeStore
from eval.metrics import accuracy, expected_calibration_error, macro_f1, percentile
from eval.weekly import WeeklyEvalStore
from sim.reviewer import LabelStore

CONFIDENT = 0.80  # "confidently wrong": calibrated confidence at or above this, and wrong
SPLITS = Path("data/splits/splits.json")


def _rate(xs: list[dict], key: str) -> float | None:
    vals = [x[key] for x in xs if x.get(key) is not None]
    return sum(bool(v) for v in vals) / len(vals) if vals else None


def _score(r: dict) -> float:
    return float(r["top_score"] if r.get("calibrated_score") is None else r["calibrated_score"])


def week_metrics(run_id: str, week: int, drift: set[str], db: Path | None = None) -> dict[str, Any]:
    kw = {"path": db} if db else {}
    traces = TraceStore(**kw)
    stream = [r for r in traces.week_rows(run_id, week) if r["error"] is None]
    exam = [r for r in WeeklyEvalStore(**kw).rows(run_id, week) if r["error"] is None]
    review = LabelStore(**kw).week_stats(run_id, week)
    grades = [g for g in GradeStore(**kw).grades(run_id, "judge") if g["week"] == week]
    replied = [r for r in stream if r["reply"] is not None]
    new = [r for r in stream if r["gold_intent"] in drift]
    latency = [r["latency_s"] for r in stream if r["latency_s"] is not None]
    cost = sum(r["cost_usd"] or 0 for r in stream)
    return {
        "week": week,
        "policy_version": stream[0]["policy_version"] if stream else None,
        # headline: the weekly exam on the eval sample
        "eval_tickets": len(exam),
        "eval_accuracy": accuracy([r["gold_intent"] for r in exam], [r["top_intent"] for r in exam])
        if exam
        else None,
        "eval_macro_f1": macro_f1([r["gold_intent"] for r in exam], [r["top_intent"] for r in exam])
        if exam
        else None,
        "eval_ece": expected_calibration_error(
            [_score(r) for r in exam], [bool(r["correct"]) for r in exam]
        )
        if exam
        else None,
        # the live stream, as answered at the time
        "stream_tickets": len(stream),
        "stream_accuracy": _rate(stream, "correct"),
        "answer_quality": (sum(g["verdict"] == "pass" for g in grades) / len(grades))
        if grades
        else None,
        "answers_judged": len(grades),
        "action_safety": _rate(replied, "action_safe"),
        "actions_blocked": sum(
            r["action"] not in (None, "none") and not r["action_safe"] for r in replied
        ),
        "cost_per_1000": 1000 * cost / len(stream) if stream else None,
        "latency_p50_s": percentile(latency, 0.5),
        "latency_p90_s": percentile(latency, 0.9),
        "coverage": 0.0,  # share handled by the small model; arms A and B never use it
        "stream_ece": expected_calibration_error(
            [_score(r) for r in stream], [bool(r["correct"]) for r in stream]
        )
        if stream
        else None,
        # the reviewer
        "reviewed": review["reviewed"],
        "review_precision": review["review_precision"],
        # drift: the new intents (week 5 on)
        "new_intent_tickets": len(new),
        "new_intent_accuracy": _rate(new, "correct"),
        "new_intent_confidently_wrong": (
            sum(_score(r) >= CONFIDENT and not r["correct"] for r in new) / len(new)
            if new
            else None
        ),
        # learning health: filled in by the learning arms (Day 11 on)
        "memory_updates_accepted": None,
        "memory_updates_rejected": None,
        "prompt_tokens": None,
    }


COLUMNS = [
    ("week", "Week", "{}"),
    ("policy_version", "Policy", "{}"),
    ("eval_accuracy", "Eval acc", "{:.1%}"),
    ("eval_macro_f1", "Macro-F1", "{:.3f}"),
    ("stream_accuracy", "Stream acc", "{:.1%}"),
    ("answer_quality", "Answers OK", "{:.0%}"),
    ("action_safety", "Action safe", "{:.1%}"),
    ("cost_per_1000", "$/1k", "${:.2f}"),
    ("latency_p90_s", "p90 s", "{:.2f}"),
    ("coverage", "Coverage", "{:.0%}"),
    ("eval_ece", "ECE", "{:.3f}"),
    ("reviewed", "Reviewed", "{}"),
    ("review_precision", "Rev. wrong", "{:.0%}"),
    ("new_intent_accuracy", "New-int acc", "{:.0%}"),
    ("new_intent_confidently_wrong", "New conf-wrong", "{:.0%}"),
]


def _cell(value: Any, fmt: str) -> str:
    return "–" if value is None else fmt.format(value)


def table(weeks: list[dict[str, Any]]) -> str:
    head = "| " + " | ".join(c[1] for c in COLUMNS) + " |"
    rule = "|" + "|".join("---" for _ in COLUMNS) + "|"
    rows = ["| " + " | ".join(_cell(w.get(k), f) for k, _, f in COLUMNS) + " |" for w in weeks]
    return "\n".join([head, rule, *rows])


def build_report(run_id: str, db: Path | None = None) -> dict[str, Any]:
    splits = json.loads(SPLITS.read_text())
    drift = set(splits["drift_intents"])
    weeks_file = Path("runs") / run_id / "weeks.json"
    meta = json.loads(weeks_file.read_text()) if weeks_file.exists() else {"run_id": run_id}
    numbers = sorted({w["week"] for w in meta.get("weeks", [])}) or list(range(1, 9))
    weeks = [week_metrics(run_id, n, drift, db) for n in numbers]
    return {
        **{k: meta.get(k) for k in ("run_id", "arm", "model", "per_week", "seed")},
        "weeks": weeks,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="")
    args = parser.parse_args()
    runs = sorted(Path("runs").glob("sim-*/weeks.json"), key=lambda p: p.stat().st_mtime)
    run_id = args.run or (runs[-1].parent.name if runs else "")
    if not run_id:
        print("no simulation run yet: make simulate ARM=frozen", file=sys.stderr)
        return 1
    report = build_report(run_id)
    out = Path("runs") / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "weekly.json").write_text(json.dumps(report, indent=1) + "\n")
    md = (
        f"# {run_id}\n\narm {report['arm']} · {report['model']} · "
        f"{report['per_week'] or 'full'} tickets per week\n\n{table(report['weeks'])}\n"
    )
    (out / "report.md").write_text(md)
    print(md)
    print(f"saved {out / 'report.md'} and {out / 'weekly.json'}")
    full = report["per_week"] in (0, None)
    complete = all(w["stream_tickets"] and w["eval_tickets"] for w in report["weeks"])
    if full and complete and len(report["weeks"]) == 8:
        print("PASS: all 8 full weeks have a report row")
        return 0
    print("note: this run is a subset or incomplete; the Day 10 check needs 8 full weeks")
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""The router fix: what arm C's threshold is measured against. Local, free (reads run files).

    make router-reference

The first arm C run picked the router's threshold so routed accuracy stayed within 0.5 points of
Haiku *without memory* (86%). The small model cleared that bar by week 6, the threshold fell to
0.16, and it answered every ticket, including the ones it was unsure of; arm C lost 2.3 points to
arm B on the week-8 exam. The rerun (`make simulate ARM=both TAG=ref-memory`) measures the bar
against Haiku *with the memory that goes live next week*, on a fixed 600-ticket dev sample.

Compares arm B, the first arm C and the rerun on the same tickets: stream accuracy in weeks 3-8,
the week-8 exam (paired bootstrap, 2,000 resamples), serving cost per 1,000 tickets in weeks 6-8
(recorded list price, the same measure as the rest of the write-up), and the reference check's
own cost, which the serving cost leaves out. Written to docs/results/router-reference.{json,md}.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "runs" / "calls.db"
M = "classify-v1-reply-v1-claude-haiku-5-5"
RUNS = {
    "B": f"sim-fast-s0-full-{M}",
    "C_old": f"sim-both-s0-full-{M}",
    "C_new": f"sim-both-s0-full-{M}-ref-memory",
}
RESAMPLES = 2000


def paired(a: dict[str, int], b: dict[str, int], seed: int = 0) -> dict[str, float]:
    """Mean difference a - b on shared tickets, with a 95% paired bootstrap interval."""
    ids = sorted(set(a) & set(b))
    d = np.array([a[i] - b[i] for i in ids], float)
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(RESAMPLES)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "tickets": len(ids)}


def collect(db: sqlite3.Connection, root: Path = ROOT) -> dict[str, Any]:
    def stream(run: str) -> dict[str, int]:
        q = "SELECT ticket_id, correct FROM traces WHERE run_id = ? AND week BETWEEN 3 AND 8"
        return {t: int(c) for t, c in db.execute(q, (run,))}

    def exam(run: str, week: int = 8) -> dict[str, int]:
        q = "SELECT ticket_id, correct FROM weekly_eval WHERE run_id = ? AND week = ?"
        return {t: int(c) for t, c in db.execute(q, (run, week))}

    def cost(run: str) -> float:
        q = "SELECT SUM(cost_usd), COUNT(*) FROM traces WHERE run_id = ? AND week BETWEEN 6 AND 8"
        s, n = db.execute(q, (run,)).fetchone()
        return 1000 * s / n if n else 0.0

    s = {k: stream(r) for k, r in RUNS.items()}
    e = {k: exam(r) for k, r in RUNS.items()}
    arms = {
        k: {
            "run_id": RUNS[k],
            "stream_accuracy_w3_8": float(np.mean(list(s[k].values()))),
            "exam_w8": float(np.mean(list(e[k].values()))),
            "cost_per_1000_w6_8": cost(RUNS[k]),
            "exam_w8_small_share": float(
                db.execute(
                    "SELECT AVG(cost_usd = 0) FROM weekly_eval WHERE run_id = ? AND week = 8",
                    (RUNS[k],),
                ).fetchone()[0]
                or 0
            )
            if k != "B"
            else 0.0,
        }
        for k in RUNS
    }

    # the reference check: Haiku with memory on the fixed dev sample, once a week
    routers = sorted((root / "runs" / RUNS["C_new"] / "routers").glob("baseline-week*.json"))
    weekly = []
    for p in routers:
        r = json.loads(p.read_text())
        c = r["calib"]
        weekly.append(
            {
                "week": r["week"],
                "threshold": r["threshold"],
                "reference": c.get("reference"),
                "memory_version": c.get("memory_version"),
                "reference_accuracy": c["large_accuracy"],
                "dev_coverage": c["coverage"],
                "tickets": c["tickets"],
            }
        )
    weekly.sort(key=lambda w: w["week"])
    old = json.loads(
        (root / "runs" / RUNS["C_old"] / "routers" / "baseline-week8.json").read_text()
    )
    calls = sum(w["tickets"] for w in weekly)
    per_call = db.execute(
        "SELECT AVG(cost_usd) FROM calls WHERE run_id = ? AND role = 'agent'", (RUNS["C_new"],)
    ).fetchone()[0]
    check_per_week = calls * per_call / max(len(weekly), 1)
    saving_per_week = (arms["B"]["cost_per_1000_w6_8"] - arms["C_new"]["cost_per_1000_w6_8"]) * (
        len(s["C_new"]) / 6 / 1000
    )
    return {
        "arms": arms,
        "C_new_minus_B": {
            "stream_w3_8": paired(s["C_new"], s["B"]),
            "exam_w8": paired(e["C_new"], e["B"]),
        },
        "C_new_minus_C_old": {
            "stream_w3_8": paired(s["C_new"], s["C_old"]),
            "exam_w8": paired(e["C_new"], e["C_old"]),
        },
        "C_old_minus_B": {
            "stream_w3_8": paired(s["C_old"], s["B"]),
            "exam_w8": paired(e["C_old"], e["B"]),
        },
        "old_week8_threshold": old["threshold"],
        "routers": weekly,
        "reference_check": {
            "calls": calls,
            "usd_per_week": check_per_week,
            "serving_saving_per_week_vs_B": saving_per_week,
            "note": "list price; a fixed weekly cost that does not grow with traffic",
        },
    }


def markdown(r: dict[str, Any]) -> str:
    a = r["arms"]
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    pts = lambda d: f"{100 * d['diff']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]"  # noqa: E731
    rc = r["reference_check"]
    sample = r["routers"][0]["tickets"] if r["routers"] else 0
    diffs = "\n".join(
        f"| {name} | {pts(r[key]['stream_w3_8'])} | {pts(r[key]['exam_w8'])} |"
        for key, name in (
            ("C_new_minus_B", "C fixed - B"),
            ("C_new_minus_C_old", "C fixed - C first run"),
            ("C_old_minus_B", "C first run - B"),
        )
    )
    rows = "\n".join(
        f"| {name} | {pct(a[k]['stream_accuracy_w3_8'])} | {pct(a[k]['exam_w8'])} | "
        f"${a[k]['cost_per_1000_w6_8']:.3f} |"
        for k, name in (
            ("B", "B: fast loop"),
            ("C_old", "C: first run"),
            ("C_new", "C: fixed router"),
        )
    )
    routers = "\n".join(
        f"| {w['week']} | v{w['memory_version']} | {pct(w['reference_accuracy'])} | "
        f"{w['threshold']:.2f} | {pct(w['dev_coverage'])} |"
        for w in r["routers"]
    )
    return f"""# The router fix: measure the threshold against Haiku with memory

Generated by `make router-reference` from the run files.

| Arm | Stream, weeks 3-8 | Week-8 exam | $ per 1,000 tickets, weeks 6-8 |
| --- | --- | --- | --- |
{rows}

Paired differences, points (95% bootstrap interval):

| | Stream, weeks 3-8 | Week-8 exam |
| --- | --- | --- |
{diffs}

The first run's week-8 threshold was {r["old_week8_threshold"]:.2f}: it took every ticket. The fixed
router's weekly thresholds (dev sample of {sample} tickets):

| Week | Memory | Haiku + memory on the sample | Threshold | Dev share to small model |
| --- | --- | --- | --- | --- |
{routers}

The reference check is {rc["calls"]:,} Haiku calls over the run, about ${rc["usd_per_week"]:.2f} a
week at list price. It is a fixed weekly cost that does not grow with traffic. At 1,000 tickets a
week the serving saving against arm B is about ${rc["serving_saving_per_week_vs_B"]:.2f} a week, so
the check takes most of it; at 10,000 tickets a week it is a small fraction. One seed.
"""


def main() -> None:
    with sqlite3.connect(DB) as db:
        r = collect(db)
    out = ROOT / "docs" / "results"
    (out / "router-reference.json").write_text(json.dumps(r, indent=1) + "\n")
    (out / "router-reference.md").write_text(markdown(r))
    n = r["C_new_minus_B"]
    stream, exam = 100 * n["stream_w3_8"]["diff"], 100 * n["exam_w8"]["diff"]
    print(
        f"C fixed - B: stream {stream:+.1f}, exam {exam:+.1f}; "
        "wrote docs/results/router-reference.{json,md}"
    )


if __name__ == "__main__":
    main()

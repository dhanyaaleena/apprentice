"""Compare the arms on the same tickets: per week, and paired tests on weeks 3-8. Local, free.

    make compare            # the full-size seed-0 runs of arms A, B and C

All numbers come from the runs' traces (stream tickets) and weekly_eval rows (the exam). Arms
replay the same stream, so each comparison is paired ticket by ticket (exact sign test on the
tickets where the two arms disagree). Writes runs/compare-<size>.json for the dashboard and
docs/results/arms.md.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

from llm.store import DEFAULT_DB

ROOT = Path(__file__).resolve().parents[2]
ARMS = {"A (frozen)": "frozen", "B (fast loop)": "fast", "C (both loops)": "both"}


def run_id(arm: str, size: str, seed: int = 0) -> str:
    return f"sim-{arm}-s{seed}-{size}-classify-v1-reply-v1-claude-haiku-5-5"


def sign_test(a_only: int, b_only: int) -> float:
    """Two-sided exact sign test on discordant tickets."""
    n, k = a_only + b_only, min(a_only, b_only)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def load(run: str) -> dict[str, Any]:
    with sqlite3.connect(DEFAULT_DB) as db:
        db.row_factory = sqlite3.Row
        stream = {
            r["ticket_id"]: dict(r)
            for r in db.execute(
                "SELECT ticket_id, week, correct, cost_usd, gold_intent, route FROM traces "
                "WHERE run_id = ? AND split = 'stream' AND error IS NULL",
                (run,),
            )
        }
        exam = {
            (r["week"], r["ticket_id"]): r["correct"]
            for r in db.execute(
                "SELECT week, ticket_id, correct FROM weekly_eval "
                "WHERE run_id = ? AND error IS NULL",
                (run,),
            )
        }
    return {"stream": stream, "exam": exam}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="full", help="full, or n100 / n250 for subset runs")
    parser.add_argument("--seeds", default="", help='e.g. "0:full,1:n250,2:n250"')
    args = parser.parse_args()
    if args.seeds:
        return seeds_summary(args.seeds)
    splits = json.loads((ROOT / "data/splits/splits.json").read_text())
    drift = set(splits["drift_intents"])
    data = {name: load(run_id(arm, args.size)) for name, arm in ARMS.items()}
    missing = [n for n, d in data.items() if not d["stream"]]
    if missing:
        print(f"no traces for {', '.join(missing)} at size {args.size}")
        return 1
    names = list(ARMS)
    weeks = sorted({t["week"] for t in data[names[0]]["stream"].values()})
    table = []
    for w in weeks:
        row: dict[str, Any] = {"week": w}
        for n in names:
            ts = [t for t in data[n]["stream"].values() if t["week"] == w]
            dr = [t for t in ts if t["gold_intent"] in drift]
            ex = [v for (wk, _), v in data[n]["exam"].items() if wk == w]
            row[n] = {
                "accuracy": sum(t["correct"] for t in ts) / len(ts) if ts else None,
                "cost_per_1000": 1000 * sum(t["cost_usd"] or 0 for t in ts) / len(ts)
                if ts
                else None,
                "new_intent_accuracy": sum(t["correct"] for t in dr) / len(dr) if dr else None,
                "exam": sum(ex) / len(ex) if ex else None,
                "small_share": (
                    sum(t["route"] == "small" for t in ts) / len(ts)
                    if ts and any(t["route"] for t in ts)
                    else None
                ),
            }
        table.append(row)

    late = [w for w in weeks if w >= 3]
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            A, B = data[a]["stream"], data[b]["stream"]
            ids = [t for t in A if t in B and A[t]["week"] in late]
            a_only = sum(A[t]["correct"] and not B[t]["correct"] for t in ids)
            b_only = sum(B[t]["correct"] and not A[t]["correct"] for t in ids)
            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "tickets": len(ids),
                    "a_accuracy": sum(A[t]["correct"] for t in ids) / len(ids),
                    "b_accuracy": sum(B[t]["correct"] for t in ids) / len(ids),
                    "a_only": a_only,
                    "b_only": b_only,
                    "p": sign_test(a_only, b_only),
                }
            )

    pct = lambda v: "   – " if v is None else f"{100 * v:5.1f}"  # noqa: E731
    print(f"stream accuracy % / exam % / $ per 1,000, size {args.size}")
    print("  week " + "".join(f"{n:>26}" for n in names))
    for r in table:
        cells = []
        for n in names:
            c = r[n]
            cost = "  –  " if c["cost_per_1000"] is None else f"{c['cost_per_1000']:.3f}"
            cells.append(f"{pct(c['accuracy'])} /{pct(c['exam'])} / ${cost}")
        print(f"  {r['week']:>4} " + "".join(f"{x:>26}" for x in cells))
    print(f"\npaired on the same stream tickets, weeks {late[0]}-{late[-1]}:")
    for p in pairs:
        print(
            f"  {p['b']} vs {p['a']}: {100 * p['b_accuracy']:.1f}% vs {100 * p['a_accuracy']:.1f}%"
            f"  ({p['b_only']} tickets only {p['b'].split()[0]} got right, {p['a_only']} only "
            f"{p['a'].split()[0]}; p = {p['p']:.2g})"
        )

    out = {
        "size": args.size,
        "arms": {n: run_id(a, args.size) for n, a in ARMS.items()},
        "weeks": table,
        "paired": pairs,
    }
    (ROOT / "runs" / f"compare-{args.size}.json").write_text(json.dumps(out, indent=1))
    doc = ROOT / "docs" / "results" / "arms.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Arms A, B and C ({args.size} size, seed 0)",
        "",
        "Stream accuracy (and the weekly exam, where it ran) per week; cost per 1,000 "
        "tickets from the recorded calls.",
        "",
        "| Week | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for r in table:
        lines.append(
            f"| {r['week']} | "
            + " | ".join(
                f"{pct(r[n]['accuracy']).strip()}%"
                + (f" (exam {pct(r[n]['exam']).strip()}%)" if r[n]["exam"] is not None else "")
                + (f", ${r[n]['cost_per_1000']:.3f}" if r[n]["cost_per_1000"] is not None else "")
                for n in names
            )
            + " |"
        )
    lines += [
        "",
        f"Paired on the same stream tickets, weeks {late[0]}-{late[-1]} (exact sign test "
        "on the tickets where the two arms disagree):",
        "",
    ]
    lines += [
        f"- {p['b']} vs {p['a']}: {100 * p['b_accuracy']:.1f}% vs "
        f"{100 * p['a_accuracy']:.1f}% ({p['b_only']} vs {p['a_only']} tickets, "
        f"p = {p['p']:.2g})"
        for p in pairs
    ]
    lines += [
        "",
        "Computed by `make compare` from the runs' traces and weekly_eval rows in runs/calls.db.",
    ]
    doc.write_text("\n".join(lines) + "\n")
    print(f"\nwritten to runs/compare-{args.size}.json and {doc.relative_to(ROOT)}")
    return 0


def seeds_summary(spec: str) -> int:
    """`spec` like "0:full,1:n250,2:n250": per seed, each arm's weeks 3-8 stream accuracy, the
    paired differences, and weeks 6-8 cost. Writes docs/results/seeds.md."""
    rows = []
    for part in spec.split(","):
        seed, size = part.split(":")
        data = {n: load(run_id(a, size, int(seed))) for n, a in ARMS.items()}
        if any(not d["stream"] for d in data.values()):
            print(f"seed {seed} ({size}): some arms have no traces yet; skipped")
            continue
        names = list(ARMS)
        acc, cost = {}, {}
        for n in names:
            late = [t for t in data[n]["stream"].values() if t["week"] >= 3]
            acc[n] = sum(t["correct"] for t in late) / len(late)
            tail = [t for t in data[n]["stream"].values() if t["week"] >= 6]
            cost[n] = 1000 * sum(t["cost_usd"] or 0 for t in tail) / len(tail)
        diffs = {}
        for a, b in ((names[0], names[1]), (names[0], names[2]), (names[1], names[2])):
            A, B = data[a]["stream"], data[b]["stream"]
            ids = [t for t in A if t in B and A[t]["week"] >= 3]
            a_only = sum(A[t]["correct"] and not B[t]["correct"] for t in ids)
            b_only = sum(B[t]["correct"] and not A[t]["correct"] for t in ids)
            diffs[f"{b.split()[0]}-{a.split()[0]}"] = {
                "diff": acc[b] - acc[a],
                "p": sign_test(a_only, b_only),
                "tickets": len(ids),
            }
        rows.append(
            {
                "seed": int(seed),
                "size": size,
                "accuracy": acc,
                "cost_weeks_6_8": cost,
                "paired": diffs,
            }
        )
    if not rows:
        return 1
    print("weeks 3-8 stream accuracy per seed; paired differences (p); $/1k in weeks 6-8")
    for r in rows:
        a = r["accuracy"]
        print(
            f"  seed {r['seed']} ({r['size']}): "
            + ", ".join(f"{n.split()[0]} {100 * v:.1f}%" for n, v in a.items())
            + " | "
            + ", ".join(
                f"{k} {100 * d['diff']:+.1f} (p {d['p']:.2g})" for k, d in r["paired"].items()
            )
            + " | "
            + ", ".join(f"{n.split()[0]} ${c:.3f}" for n, c in r["cost_weeks_6_8"].items())
        )
    (ROOT / "runs" / "compare-seeds.json").write_text(json.dumps(rows, indent=1))
    doc = ROOT / "docs" / "results" / "seeds.md"
    lines = [
        "# Arms across seeds",
        "",
        "Seed 0 is the full-size run (1,000 tickets a week); seeds 1-2 use 250 a week to "
        "save cost. A seed changes which tickets the reviewer samples at random, so the "
        "learning arms learn from different labels. Differences are paired on the same "
        "stream tickets, weeks 3-8 (exact sign test).",
        "",
        "| Seed | Size | A | B | C | B - A | C - A | C - B | $/1k weeks 6-8 (A / B / C) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        a, d, c = r["accuracy"], r["paired"], r["cost_weeks_6_8"]
        lines.append(
            f"| {r['seed']} | {r['size']} | "
            + " | ".join(f"{100 * v:.1f}%" for v in a.values())
            + " | "
            + " | ".join(f"{100 * x['diff']:+.1f} (p {x['p']:.2g})" for x in d.values())
            + " | "
            + " / ".join(f"${v:.3f}" for v in c.values())
            + " |"
        )
    lines += ["", "Computed by `make compare SEEDS=...` from the runs' traces."]
    doc.write_text("\n".join(lines) + "\n")
    print(f"written to {doc.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

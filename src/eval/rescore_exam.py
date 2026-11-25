"""Re-score a run's weekly exam with the agent as it stood in each exam week.

    make exam-rescore RUN=sim-both-…

Until 2026-11-25 the weekly exam classified with the bare classifier (no memory examples or rules,
no router), so arms B and C's exams measured frozen Haiku, not what they had learned. This
rebuilds each exam week's agent from the run's own logs (the memory version and the small model
that were live during that week: the last ones their gates accepted in earlier weeks), replaces
that week's exam rows, and refreshes runs/<run>/weeks.json.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import yaml

from agent import setup
from eval.report import week_metrics
from eval.weekly import WeeklyEvalStore, run_weekly_eval
from llm.store import DEFAULT_DB
from memory.embed import Embedder
from memory.examples import ExampleIndex
from memory.gate import gate_log
from memory.store import MemoryStore
from small_model.deploy_gate import GateLog
from small_model.router import Router, SmallModel

ROOT = Path(__file__).resolve().parents[2]


def live_memory_version(run_id: str, week: int) -> int:
    log = gate_log(ROOT / "runs" / run_id / "memory")
    accepted = [g for g in log if g.get("week", 0) < week and g["accepted"]]
    return accepted[-1]["candidate"] if accepted else 0


def live_small_model(run_id: str, week: int) -> str | None:
    accepted = [r for r in GateLog().rows(run_id) if r["week"] < week and r["accepted"]]
    return accepted[-1]["candidate"] if accepted else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run = args.run
    cfg = yaml.safe_load((ROOT / "config/run.yaml").read_text())
    weeks = cfg["eval"].get("exam_weeks") or list(range(1, 9))
    s = setup.build("pending", replies=False)
    s.client.ledger.run_id = f"{run}-exam-rescore"
    agent, embedder = s.agent, Embedder()
    store, mem_dir = WeeklyEvalStore(), ROOT / "runs" / run / "memory"
    eval_ids = sorted(s.splits["eval_weekly"])
    for w in weeks:
        v = live_memory_version(run, w) if mem_dir.exists() else None
        if v is not None:
            memory = MemoryStore(mem_dir).load(v)
            agent.memory, agent.index = memory, ExampleIndex(memory.examples, embedder)
            agent.examples_per_ticket = int(cfg["fast_loop"]["max_examples"])
        else:
            agent.memory = agent.index = None
        small = live_small_model(run, w)
        if small:
            k = int(small.rsplit("week", 1)[1])
            agent.router = Router.load(ROOT / "runs" / run / "routers" / f"baseline-week{k}.json")
            agent.small = SmallModel(
                "baseline",
                embedder=embedder,
                baseline=ROOT / "runs" / run / "small_models" / f"baseline-week{k}.npz",
            )
        else:
            agent.router = agent.small = None
        with sqlite3.connect(DEFAULT_DB) as db:
            db.execute("DELETE FROM weekly_eval WHERE run_id = ? AND week = ?", (run, w))
        ok = run_weekly_eval(agent, s.tickets, eval_ids, run_id=run, week=w, store=store)
        rows = [r for r in store.rows(run, w) if r["error"] is None]
        acc = sum(r["correct"] for r in rows) / len(rows) if rows else float("nan")
        print(
            f"  week {w}: memory v{v}, small model {small or 'none'}: exam {100 * acc:.1f}% "
            f"on {len(rows)}" + ("" if ok else " (stopped: budget)"),
            flush=True,
        )
        if not ok:
            return 1

    path = ROOT / "runs" / run / "weeks.json"
    data = json.loads(path.read_text())
    drift = set(s.splits["drift_intents"])
    for w in data["weeks"]:
        w.update(week_metrics(run, w["week"], drift))
    path.write_text(json.dumps(data, indent=1) + "\n")
    print(f"weeks.json refreshed; spent ${s.client.ledger.spent_usd:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

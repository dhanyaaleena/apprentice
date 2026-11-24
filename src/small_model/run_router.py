"""Day 19: build a router per week and report coverage and routed accuracy. Local, free.

    make router            # all weeks, for the baseline, fine-tuned mpnet and their 50/50 mix

For week n: the small model trained on weeks 1..n is calibrated (temperature scaling) on week
n's held-out reviewer labels, and the threshold is picked on that same slice so routed accuracy
stays within 0.5 points of the large model's (Haiku, from the frozen run's traces). Reported:

- on the held-out slice (the "Done when"): coverage, routed accuracy, Haiku's accuracy;
- on week n+1's stream tickets, which week n's router would actually see: coverage, routed
  accuracy, Haiku alone, the small model's confidently-wrong answers on intents it has never
  seen, and the cost per 1,000 tickets from the recorded call costs.

Routers are written once to runs/<run>/routers/; results go to the `routers` table.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from agent.trace import TraceStore
from llm.store import DEFAULT_DB
from memory.embed import Embedder
from small_model.dataset import TrainSetStore, read
from small_model.router import (
    Router,
    SmallModel,
    apply_temperature,
    choose_threshold,
    fit_temperature,
    protected_intents,
)
from small_model.run_dataset import DEFAULT_RUN

ROOT = Path(__file__).resolve().parents[2]
MODELS = (
    "baseline",
    "mpnet",
    "combined",
    "guarded",
    "guarded-full",
)  # guarded: combined + per-intent guard

SCHEMA = """
CREATE TABLE IF NOT EXISTS routers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    run_id TEXT NOT NULL,
    week INTEGER NOT NULL,
    model TEXT NOT NULL,           -- baseline | mpnet | combined
    temperature REAL NOT NULL,
    threshold REAL NOT NULL,
    path TEXT NOT NULL,
    calib_json TEXT NOT NULL,      -- the held-out slice: coverage, routed and Haiku accuracy
    next_week_json TEXT,           -- week n+1's stream tickets routed by this router
    UNIQUE (run_id, week, model)
);
"""


class RouterStore:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def save(self, run_id: str, r: Router, path: str, next_week: dict | None) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO routers (ts, run_id, week, model, temperature, threshold, "
                "path, calib_json, next_week_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    time.time(),
                    run_id,
                    r.week,
                    r.model,
                    r.temperature,
                    r.threshold,
                    path,
                    json.dumps(r.calib),
                    json.dumps(next_week) if next_week else None,
                ),
            )

    def rows(self, run_id: str | None = None) -> list[dict[str, Any]]:
        sql, args = "SELECT * FROM routers", ()
        if run_id:
            sql, args = sql + " WHERE run_id = ?", (run_id,)
        with self._connect() as db:
            out = [dict(r) for r in db.execute(sql + " ORDER BY model, week", args)]
        for r in out:
            r["calib"] = json.loads(r.pop("calib_json"))
            r["next_week"] = json.loads(r["next_week_json"]) if r["next_week_json"] else None
            r.pop("next_week_json")
        return out


def small_model(kind: str, run: str, week: int, embedder: Embedder, weight: float) -> SmallModel:
    src = ROOT / "runs" / run / "small_models"
    base, logits = src / f"baseline-week{week}.npz", src / "mpnet" / f"week{week}.npz"
    if kind == "baseline":
        return SmallModel(kind, baseline=base, embedder=embedder)
    if kind == "mpnet":
        return SmallModel(kind, logits=logits)
    if kind.startswith("guarded"):
        kind = "combined"
    return SmallModel(kind, baseline=base, logits=logits, weight=weight, embedder=embedder)


def call_costs(run: str) -> tuple[float, float]:
    """Mean recorded cost of the classification call and of the reply call per ticket."""
    with sqlite3.connect(DEFAULT_DB) as db:
        row = db.execute(
            "SELECT AVG(c1.cost_usd), AVG(c2.cost_usd) FROM traces t "
            "JOIN calls c1 ON c1.id = json_extract(t.call_ids_json, '$[0]') "
            "JOIN calls c2 ON c2.id = json_extract(t.call_ids_json, '$[1]') "
            "WHERE t.run_id = ? AND t.error IS NULL",
            (run,),
        ).fetchone()
    return float(row[0] or 0), float(row[1] or 0)


DEV_HAIKU_RUNS = (  # Haiku's answers on 600 random dev tickets, already paid for (Days 4 and 6)
    "day4-canary-classify-v1-claude-haiku-5-5",
    "day6-calib-fit-classify-v1-claude-haiku-5-5",
)


DEV_HAIKU_RUNS_FULL = (*DEV_HAIKU_RUNS, "dev-rest-classify-v1-claude-haiku-5-5")  # make dev-haiku


def dev_slice(full: bool = False) -> list[dict[str, Any]]:
    """Dev tickets with true labels and Haiku's answer: a fair sample of all traffic. (The
    reviewed tickets are not: the reviewer saw only Haiku's least-sure tickets, where Haiku is
    right ~55% of the time, so "match Haiku" there is met by routing everything.)"""
    runs = DEV_HAIKU_RUNS_FULL if full else DEV_HAIKU_RUNS
    with sqlite3.connect(DEFAULT_DB) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            f"SELECT ticket_id, message, gold_intent, top_intent FROM traces WHERE run_id IN "
            f"({','.join('?' * len(runs))}) AND error IS NULL ORDER BY ticket_id",
            runs,
        ).fetchall()
    seen, out = set(), []
    for r in rows:
        if r["ticket_id"] not in seen:
            seen.add(r["ticket_id"])
            out.append(dict(r))
    return out


def evaluate(router: Router, sm: SmallModel, ids, texts, gold, large_ok) -> dict[str, Any]:
    dec = router.decide(sm, ids, texts)
    use = np.array([d["use_small"] for d in dec])
    small = np.array([d["intent"] == g for d, g in zip(dec, gold, strict=True)])
    large = np.array(large_ok, bool)
    known = set(sm.classes)
    unknown = np.array([g not in known for g in gold])
    return {
        "tickets": len(ids),
        "coverage": float(use.mean()),
        "routed_accuracy": float(np.where(use, small, large).mean()),
        "haiku_accuracy": float(large.mean()),
        "small_accuracy_covered": float(small[use].mean()) if use.any() else None,
        "unknown_tickets": int(unknown.sum()),
        "unknown_routed_to_small": int((unknown & use).sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=DEFAULT_RUN)
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "config/run.yaml").read_text())["slow_loop"]
    gap = float(cfg["routed_accuracy_max_gap"])
    weight = float(cfg.get("router", {}).get("mix_weight", 0.5))
    run = args.run
    traces = TraceStore()
    haiku = {w: {t["ticket_id"]: t for t in traces.week_rows(run, w)} for w in range(1, 9)}
    allweeks = {k: v for d in haiku.values() for k, v in d.items()}
    sets = {s["week"]: s for s in TrainSetStore().sets(run) if s["variant"] == "full"}
    classify_cost, reply_cost = call_costs(run)
    slices = {False: dev_slice(), True: dev_slice(full=True)}
    embedder = Embedder()
    store = RouterStore()
    out_dir = ROOT / "runs" / run / "routers"
    print(
        f"{run}: temperature and threshold chosen on random dev tickets Haiku answered "
        f"({len(slices[False])}, or {len(slices[True])} for *-full routers); routed accuracy "
        f"may trail Haiku's by at most {100 * gap:.1f} points"
    )
    print(f"recorded cost per ticket: classify ${classify_cost:.6f}, reply ${reply_cost:.6f}")
    pct = lambda v: "   –  " if v is None else f"{100 * v:5.1f}%"  # noqa: E731
    for kind in MODELS:
        dev = slices[kind.endswith("-full")]
        dev_ids, dev_texts = [d["ticket_id"] for d in dev], [d["message"] for d in dev]
        dev_gold = [d["gold_intent"] for d in dev]
        dev_haiku = [d["top_intent"] == d["gold_intent"] for d in dev]
        print(f"\n{kind}")
        print(
            f"  {'wk':>2} {'T':>5} {'thresh':>6} | dev: {'cover':>6} {'routed':>6} {'Haiku':>6} "
            f"| held-out: {'cover':>6} {'routed':>6} {'Haiku':>6} | next week: {'cover':>6} "
            f"{'routed':>6} {'Haiku':>6} {'new→small':>10} {'$/1k':>6}"
        )
        for w in sorted(sets):
            sm = small_model(kind, run, w, embedder, weight)
            pos = {c: i for i, c in enumerate(sm.classes)}
            p = sm.probs(dev_ids, dev_texts)
            t = fit_temperature(p, [pos.get(g, -1) for g in dev_gold])
            q = apply_temperature(p, t)
            conf = q.max(axis=1)
            small_pred = [sm.classes[i] for i in q.argmax(axis=1)]
            small_ok = [a == g for a, g in zip(small_pred, dev_gold, strict=True)]
            protect = []
            if kind.startswith("guarded"):  # intents the small model is clearly weaker at, on dev
                protect = protected_intents(dev_gold, small_pred, [d["top_intent"] for d in dev])
            router = Router(kind, w, t, 1.0, protect=protect)
            allowed = ~router.guarded(sm, q)
            th = choose_threshold(conf, small_ok, dev_haiku, gap, allowed=allowed)
            router.threshold = th.threshold
            router.calib = {"slice": "dev", **th.__dict__, "protected": protect}
            router.sources = sm.sources
            path = out_dir / f"{kind}-week{w}.json"
            if path.exists():
                old = Router.load(path)
                if (round(old.temperature, 6), round(old.threshold, 6)) != (
                    round(t, 6),
                    round(th.threshold, 6),
                ):
                    raise SystemExit(
                        f"{path} exists with different settings; routers are "
                        "written once (move it aside to rebuild)"
                    )
            else:
                router.save(path)

            rows = [r for r in read(ROOT / sets[w]["path"]) if r["split"] == "calib"]
            held = evaluate(
                router,
                sm,
                [r["ticket_id"] for r in rows],
                [r["text"] for r in rows],
                [r["label"] for r in rows],
                [allweeks[r["ticket_id"]]["top_intent"] == r["label"] for r in rows],
            )
            router.calib["heldout"] = held
            nxt = None
            if haiku.get(w + 1):
                tk = list(haiku[w + 1].values())
                nxt = evaluate(
                    router,
                    sm,
                    [x["ticket_id"] for x in tk],
                    [x["message"] for x in tk],
                    [x["gold_intent"] for x in tk],
                    [bool(x["correct"]) for x in tk],
                )
                nxt["week"] = w + 1
                nxt["cost_per_1000"] = 1000 * (classify_cost * (1 - nxt["coverage"]) + reply_cost)
                nxt["haiku_cost_per_1000"] = 1000 * (classify_cost + reply_cost)
            store.save(run, router, str(path.relative_to(ROOT)), nxt)
            line = (
                f"  {w:>2} {t:>5.2f} {th.threshold:>6.3f} | {'':5}{pct(th.coverage)} "
                f"{pct(th.routed_accuracy)} {pct(th.large_accuracy)} | {'':10}"
                f"{pct(held['coverage'])} {pct(held['routed_accuracy'])} "
                f"{pct(held['haiku_accuracy'])} |"
            )
            if nxt:
                line += (
                    f" {'':11}{pct(nxt['coverage'])} {pct(nxt['routed_accuracy'])} "
                    f"{pct(nxt['haiku_accuracy'])} "
                    f"{nxt['unknown_routed_to_small']:>4} of {nxt['unknown_tickets']:<4} "
                    f"{nxt['cost_per_1000']:>6.3f}"
                )
            print(line)
    print("\nPASS: coverage and routed accuracy reported on the held-out slice")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

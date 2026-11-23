"""Day 17: train the baseline on each week's training set and report its eval accuracy. Local and
free: no API calls.

    make baseline                     # sets built from the full frozen Haiku run
    make baseline RUN=sim-…

Each model is scored on the weekly eval sample (1,000 tickets, never in any training set) next to
Haiku on the same tickets. Models are written once to runs/<run>/small_models/; the results go to
the `small_models` table in runs/calls.db and the dashboard's Small model tab.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from agent.trace import TraceStore
from memory.embed import Embedder
from sim.banking77 import load_all
from small_model.baseline import LinearModel, train
from small_model.dataset import TrainSetStore, read, rows_hash
from small_model.evaluate import score
from small_model.registry import ModelRegistry
from small_model.run_dataset import DEFAULT_RUN

ROOT = Path(__file__).resolve().parents[2]
HAIKU_EVAL = "eval-frozen-classify-v1-reply-v1-claude-haiku-5-5"


def model_path(run_id: str, week: int, variant: str, kind: str = "baseline") -> Path:
    suffix = "" if variant == "full" else "-" + variant.replace("_", "-")
    return ROOT / "runs" / run_id / "small_models" / f"{kind}-week{week}{suffix}.npz"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=DEFAULT_RUN)
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "config/run.yaml").read_text())
    c = float(cfg["slow_loop"]["baseline_c"])
    seed = int(cfg["seeds"][0])

    sets = TrainSetStore().sets(args.run)
    if not sets:
        print(f"no training sets for {args.run}: run `make train-sets` first", file=sys.stderr)
        return 1
    splits = json.loads((ROOT / "data/splits/splits.json").read_text())
    tickets = load_all()
    eval_ids = sorted(splits["eval_weekly"])
    gold = [tickets[t].intent for t in eval_ids]
    drift = set(splits["drift_intents"])
    embedder = Embedder()
    x_eval = embedder.encode([tickets[t].text for t in eval_ids])

    haiku = [r for r in TraceStore().page(HAIKU_EVAL, limit=10_000)["rows"] if r["error"] is None]
    haiku_acc = sum(r["correct"] for r in haiku) / len(haiku) if haiku else None

    registry = ModelRegistry()
    print(
        f"baseline: {embedder.model} embeddings + logistic regression (C={c}); "
        f"eval on {len(eval_ids)} weekly-eval tickets"
        + (f"; Haiku on the same tickets: {haiku_acc:.1%}" if haiku_acc else "")
    )
    for variant in ("full", "reviewer_only"):
        print(f"\n{variant}")
        print(
            f"  {'week':>4} {'train':>6} {'intents':>7} {'accuracy':>8} {'macro-F1':>8} "
            f"{'new intents':>11} {'unseen, >=90% sure':>18} {'secs':>5}"
        )
        for s in [s for s in sets if s["variant"] == variant]:
            path = ROOT / s["path"]
            rows = read(path)
            if rows_hash(rows) != s["sha256"]:
                print(f"training set {s['path']} does not match its recorded hash", file=sys.stderr)
                return 1
            out = model_path(args.run, s["week"], variant)
            done = registry.get(args.run, s["week"], variant, "baseline")
            if done and out.exists():
                m, training, digest = LinearModel.load(out), done["training"], done["sha256"]
            else:
                m, training = train(rows, embedder, c=c, seed=seed)
                digest = m.save(out)
            pred, conf = m.predict(x_eval)
            metrics = score(gold, pred, conf, drift=drift, known=set(m.classes))
            if not done:
                registry.save(
                    run_id=args.run,
                    week=s["week"],
                    variant=variant,
                    kind="baseline",
                    path=str(out.relative_to(ROOT)),
                    sha256=digest,
                    train_set_sha256=s["sha256"],
                    training={**training, "haiku_eval_accuracy": haiku_acc},
                    metrics=metrics,
                )
            da = metrics["drift_accuracy"]
            print(
                f"  {s['week']:>4} {training['train_rows']:>6} {training['classes']:>7} "
                f"{metrics['accuracy']:>8.1%} {metrics['macro_f1']:>8.3f} "
                f"{'' if da is None else f'{da:.1%}':>11} "
                f"{metrics['unseen_confident']:>8} of {metrics['unseen_tickets']:<7} "
                f"{training['seconds']:>5}"
            )
    print("\nPASS: eval accuracy reported for each week's training set")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

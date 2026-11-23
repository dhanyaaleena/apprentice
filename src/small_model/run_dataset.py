"""Build the weekly training sets from a simulation run's traces and reviewer labels. No API calls.

    make train-sets                       # the full frozen Haiku run
    make train-sets RUN=sim-fast-…        # any simulation run

Prints counts and the hash for each week and variant; records them in runs/calls.db.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from agent.trace import TraceStore
from sim.reviewer import LabelStore
from small_model.dataset import VARIANTS, TrainSetStore, build_week

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = "sim-frozen-s0-full-classify-v1-reply-v1-claude-haiku-5-5"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=DEFAULT_RUN)
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "config/run.yaml").read_text())["slow_loop"]
    min_conf, holdout = float(cfg["pseudo_label_min_conf"]), float(cfg["calibration_holdout"])

    traces_store = TraceStore()
    weeks = sorted({w for w in range(1, 9) if traces_store.week_rows(args.run, w)})
    if not weeks:
        print(f"no stream traces for {args.run}", file=sys.stderr)
        return 1
    traces = [{**t, "week": w} for w in weeks for t in traces_store.week_rows(args.run, w)]
    labels = LabelStore().labels(args.run)
    splits = json.loads((ROOT / "data/splits/splits.json").read_text())
    held_out = {t for k in ("dev", "canary", "eval_weekly", "eval_full") for t in splits[k]}
    if held_out & {t["ticket_id"] for t in traces}:
        print("stream traces include dev or eval tickets", file=sys.stderr)
        return 1

    store = TrainSetStore()
    print(
        f"{args.run}: weeks {weeks[0]}-{weeks[-1]}, {len(traces)} tickets, "
        f"{len(labels)} reviewer labels; model labels at confidence >= {min_conf}, "
        f"{holdout:.0%} of reviewer labels held out for calibration"
    )
    for variant in VARIANTS:
        print(f"\n{variant}")
        print(
            f"  {'week':>4} {'rows':>6} {'train':>6} {'calib':>6} {'reviewer':>8} "
            f"{'model':>6} {'new':>5} {'intents':>7} {'model ok':>8}  sha256"
        )
        for w in weeks:
            s = build_week(
                ROOT,
                args.run,
                w,
                traces,
                labels,
                variant=variant,
                min_conf=min_conf,
                holdout_rate=holdout,
                store=store,
            )
            st = s.stats
            acc = st["model_label_accuracy"]
            print(
                f"  {w:>4} {st['rows']:>6} {st['train']:>6} {st['calib']:>6} "
                f"{st['reviewer']:>8} {st['model']:>6} {st['new_this_week']:>5} "
                f"{st['intents']:>7} {'' if acc is None else f'{acc:.1%}':>8}  "
                f"{s.sha256[:16]}{'' if s.written else '  (unchanged)'}"
            )
    print(f"\nfiles in data/train_sets/{args.run}/ (gitignored); records in runs/calls.db")
    print("PASS: counts and hashes printed per week")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

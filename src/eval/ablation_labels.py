"""Day 23 ablation: the slow loop with reviewer labels only (no Haiku labels). Local, free.

    make ablation-labels

For each week, two small models trained on the same run's training sets, one with reviewer +
Haiku (>= 0.90) labels and one with reviewer labels only: their weekly-eval accuracy, the share
of dev tickets their router would take (threshold picked on the dev tickets Haiku answered, as in
Day 19), and whether the deploy gate (current rule) would let them replace Haiku alone. Nothing
here moves a live pointer or writes the deploy log: it answers "do the large-model labels help,
or quietly teach the small model the big model's mistakes?" Written to
docs/results/ablation-labels.{md,json}.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from memory.embed import Embedder
from small_model.deploy_gate import NONE, GatePolicy, decide
from small_model.registry import ModelRegistry
from small_model.router import (
    Router,
    SmallModel,
    apply_temperature,
    choose_threshold,
    fit_temperature,
)
from small_model.run_dataset import DEFAULT_RUN
from small_model.run_deploy_gate import Scorer
from small_model.run_router import dev_slice

ROOT = Path(__file__).resolve().parents[2]


def router_for(sm: SmallModel, dev: list[dict], gap: float, week: int) -> Router:
    p = sm.probs([d["ticket_id"] for d in dev], [d["message"] for d in dev])
    pos = {c: i for i, c in enumerate(sm.classes)}
    gold = [d["gold_intent"] for d in dev]
    t = fit_temperature(p, [pos.get(g, -1) for g in gold])
    q = apply_temperature(p, t)
    ok = [sm.classes[i] == g for i, g in zip(q.argmax(axis=1), gold, strict=True)]
    th = choose_threshold(
        q.max(axis=1), ok, [d["top_intent"] == d["gold_intent"] for d in dev], gap
    )
    return Router(sm.name, week, t, th.threshold, calib={"slice": "dev", **th.__dict__})


def main() -> int:
    run = DEFAULT_RUN
    slow = yaml.safe_load((ROOT / "config/run.yaml").read_text())["slow_loop"]
    gap = float(slow["routed_accuracy_max_gap"])
    policy = GatePolicy.from_config(slow)
    reg = ModelRegistry()
    scorer, embedder, dev = Scorer(run), Embedder(), dev_slice(full=True)
    haiku = scorer.score(NONE, None, None)
    folder = ROOT / "runs" / run / "small_models"
    rows = []
    print(
        f"{run}: reviewer + Haiku labels vs reviewer labels only; gate rule {policy.name}; "
        f"Haiku alone {100 * haiku.accuracy:.1f}% on the weekly eval"
    )
    print(
        f"  {'week':>4} | {'labels':<16} {'train':>6} {'model':>6} {'router':>7} "
        f"{'system':>7} {'gate vs Haiku'}"
    )
    for w in range(1, 9):
        for variant, suffix, label in (
            ("full", "", "reviewer + Haiku"),
            ("reviewer_only", "-reviewer-only", "reviewer only"),
        ):
            m = reg.get(run, w, variant, "baseline")
            sm = SmallModel(
                variant, baseline=folder / f"baseline-week{w}{suffix}.npz", embedder=embedder
            )
            router = router_for(sm, dev, gap, w)
            sys = scorer.score(f"{variant}-week{w}", router, sm)
            d = decide(sys, haiku, policy)
            row = {
                "week": w,
                "labels": variant,
                "train_rows": m["training"]["train_rows"],
                "model_accuracy": m["metrics"]["accuracy"],
                "router_dev_coverage": router.calib["coverage"],
                "system_accuracy": sys.accuracy,
                "system_coverage": sys.coverage,
                "cost_per_1000": sys.cost_per_1000,
                "gate_accepts": d.accepted,
                "gate_reason": d.reason,
            }
            rows.append(row)
            print(
                f"  {w:>4} | {label:<16} {row['train_rows']:>6} "
                f"{100 * row['model_accuracy']:>5.1f}% {100 * row['router_dev_coverage']:>6.1f}% "
                f"{100 * sys.accuracy:>6.1f}% {'accepts' if d.accepted else 'refuses'}"
            )
    out = ROOT / "docs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ablation-labels.json").write_text(
        json.dumps(
            {"run": run, "policy": policy.name, "haiku_alone": haiku.accuracy, "rows": rows},
            indent=1,
        )
    )
    lines = [
        "# Ablation: reviewer labels only",
        "",
        "Does the slow loop need the large model's labels? Same run, same weeks; the small "
        "model trained on reviewer + Haiku (>= 0.90) labels vs reviewer labels only. "
        f"Weekly-eval accuracy; Haiku alone is {100 * haiku.accuracy:.1f}%. The gate column "
        f"is what the deploy gate ({policy.name}) would decide against Haiku alone.",
        "",
        "| Week | Labels | Training rows | Small model | Router takes (dev) | Whole system "
        "| Gate vs Haiku |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['week']} | {r['labels'].replace('_', ' ')} | {r['train_rows']:,} | "
            f"{100 * r['model_accuracy']:.1f}% | {100 * r['router_dev_coverage']:.1f}% | "
            f"{100 * r['system_accuracy']:.1f}% | {'accepts' if r['gate_accepts'] else 'refuses'} |"
        )
    lines += [
        "",
        "Computed by `make ablation-labels` from the saved small models, the dev "
        "tickets Haiku answered and Haiku's weekly-eval answers.",
    ]
    (out / "ablation-labels.md").write_text("\n".join(lines) + "\n")
    print("written to docs/results/ablation-labels.{md,json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

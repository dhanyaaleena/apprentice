"""Fit the confidence calibration on dev, then check it on the held-out canary tickets.

    make calibrate               # 400 dev tickets (never canary, never eval)
    make calibrate N=600 MODEL=claude-haiku-5-5

Writes data/calibration/<prompt>--<model>.json. Every later run with that prompt and model loads
it and records a calibrated confidence next to the raw one.
"""

from __future__ import annotations

import argparse
import random

from agent import setup
from agent.batch import announce, run_batch
from agent.calibration import IsotonicCalibrator, calibration_name
from agent.classify_llm import PROMPT_VERSION
from agent.trace import TraceStore
from eval.metrics import expected_calibration_error, reliability

FIT_SEED = 7


def fit_ticket_ids(splits: dict, n: int) -> list[str]:
    """A fixed sample of dev tickets that are not canary (canary is the held-out check)."""
    pool = sorted(set(splits["dev"]) - set(splits["canary"]))
    random.Random(FIT_SEED).shuffle(pool)
    return sorted(pool[:n])


def report(label: str, scores: list[float], correct: list[bool]) -> float:
    ece = expected_calibration_error(scores, correct)
    print(f"  {label}: ECE {ece:.3f}")
    for b in reliability(scores, correct, bins=5):
        print(
            f"    confidence {b['lo']:.1f}-{b['hi']:.1f}: {b['n']:4d} tickets, "
            f"says {b['confidence']:.0%}, actually right {b['accuracy']:.0%}"
        )
    return ece


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--model", default="")
    args = parser.parse_args()

    s = setup.build("pending", replies=False, agent_model=args.model or None, calibrate=False)
    run_id = f"day6-calib-fit-{PROMPT_VERSION}-{s.model}"
    s.client.ledger.run_id = run_id
    traces = TraceStore()
    ids = fit_ticket_ids(s.splits, args.n)
    print(f"classifying {len(ids)} dev tickets for calibration with {s.model} ({run_id})")
    announce(traces, s.model, False, ids, run_id, s.client.ledger.budget_usd)
    run_batch(
        s.agent,
        s.tickets,
        ids,
        run_id=run_id,
        split="dev",
        traces=traces,
        progress=lambda d, n: print(f"  {d}/{n}  spent ${s.client.ledger.spent_usd:.4f}"),
    )

    fit = [r for r in traces.page(run_id, limit=100_000)["rows"] if r["error"] is None]
    scores, correct = [r["top_score"] for r in fit], [bool(r["correct"]) for r in fit]
    cal = IsotonicCalibrator.fit(scores, correct, name=calibration_name(PROMPT_VERSION, s.model))
    path = cal.save()
    print(f"\nfitted on {len(fit)} dev tickets ({sum(correct)} right); saved {path}")

    print("\nOn the fit tickets:")
    report("raw", scores, correct)
    report("calibrated", [cal(x) for x in scores], correct)

    canary_run = next(
        (
            r["run_id"]
            for r in traces.runs()
            if r["run_id"].startswith(f"day4-canary-{PROMPT_VERSION}")
            and r["model"] == s.model
            and not r["errors"]
        ),
        None,
    )
    if canary_run:
        held = [r for r in traces.page(canary_run, limit=100_000)["rows"] if r["error"] is None]
        hs, hc = [r["top_score"] for r in held], [bool(r["correct"]) for r in held]
        print(f"\nHeld out: {len(held)} canary tickets from {canary_run} (not used to fit):")
        before = report("raw", hs, hc)
        after = report("calibrated", [cal(x) for x in hs], hc)
        print(f"\ncalibration error on held-out tickets: {before:.3f} -> {after:.3f}")
    print(f"spent ${s.client.ledger.spent_usd:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

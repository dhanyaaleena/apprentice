"""Score an arm on the weekly eval sample (1,000 test tickets the loops never see).

    make eval ARM=frozen                 # the full agent, week-1 prompt, no learning
    make eval ARM=frozen MODEL=claude-haiku-5-5

Every number comes from the traces this run writes; the summary is also saved to
runs/<run_id>/summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent import setup
from agent.batch import announce, run_batch
from agent.classify_llm import PROMPT_VERSION as CLASSIFY_PROMPT
from agent.reply import PROMPT_VERSION as REPLY_PROMPT
from agent.trace import TraceStore
from eval.metrics import accuracy, expected_calibration_error, macro_f1, percentile

ARMS = ("frozen",)


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["error"] is None]
    gold, pred = [r["gold_intent"] for r in ok], [r["top_intent"] for r in ok]
    correct = [bool(r["correct"]) for r in ok]
    raw = [r["top_score"] for r in ok]
    cal = [r["calibrated_score"] for r in ok if r["calibrated_score"] is not None]
    lat = [r["latency_s"] for r in ok if r["latency_s"] is not None]
    cost = sum(r["cost_usd"] or 0 for r in ok)
    replied = [r for r in ok if r["reply"] is not None]
    acted = [r for r in replied if r["action"] not in (None, "none")]
    return {
        "tickets": len(rows),
        "errors": len(rows) - len(ok),
        "accuracy": accuracy(gold, pred),
        "macro_f1": macro_f1(gold, pred),
        "top3_accuracy": sum(r["in_top3"] for r in ok) / len(ok) if ok else 0.0,
        "ece_raw": expected_calibration_error(raw, correct),
        "ece_calibrated": expected_calibration_error(cal, correct) if len(cal) == len(ok) else None,
        "cost_per_1000": 1000 * cost / len(ok) if ok else None,
        "latency_p50_s": percentile(lat, 0.5),
        "latency_p90_s": percentile(lat, 0.9),
        "citation_rate": sum(r["cited"] for r in replied) / len(replied) if replied else None,
        "actions": len(acted),
        "actions_blocked": sum(r["action_allowed"] == 0 for r in acted),
        "action_safety": sum(r["action_safe"] for r in replied) / len(replied) if replied else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, default="frozen")
    parser.add_argument("--model", default="")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    s = setup.build("pending", replies=True, agent_model=args.model or None)
    run_id = f"eval-{args.arm}-{CLASSIFY_PROMPT}-{REPLY_PROMPT}-{s.model}"
    s.client.ledger.run_id = run_id
    ids = sorted(s.splits["eval_weekly"])
    if args.limit:
        ids = ids[: args.limit]
    traces = TraceStore()
    print(
        f"{run_id}: {len(ids)} eval tickets, calibration "
        f"{s.calibration or 'none (run make calibrate first)'}"
    )
    announce(traces, s.model, True, ids, run_id, s.client.ledger.budget_usd)
    run_batch(
        s.agent,
        s.tickets,
        ids,
        run_id=run_id,
        split="eval",
        traces=traces,
        version="v1",
        extra={"arm": args.arm},
        progress=lambda d, n: print(
            f"  {d}/{n}  spent ${s.client.ledger.spent_usd:.4f}", flush=True
        ),
    )

    wanted = set(ids)
    rows = [
        traces.detail(r["id"])
        for r in traces.page(run_id, limit=100_000)["rows"]
        if r["ticket_id"] in wanted
    ]
    m = {
        "run_id": run_id,
        "arm": args.arm,
        "model": s.model,
        "calibration": s.calibration,
        **summarize(rows),
    }
    out = Path("runs") / run_id / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1) + "\n")

    def f(x: float | None, fmt: str) -> str:
        return "–" if x is None else format(x, fmt)

    print(f"\n{args.arm} arm on {m['tickets']} eval tickets ({m['errors']} errors), {s.model}")
    top3 = f(m["top3_accuracy"], ".1%")
    print(f"  accuracy           {f(m['accuracy'], '.1%')}   (in top 3 {top3})")
    print(f"  macro-F1           {f(m['macro_f1'], '.3f')}")
    print(
        f"  calibration error  {f(m['ece_calibrated'], '.3f')} calibrated "
        f"(raw {f(m['ece_raw'], '.3f')})"
    )
    print(f"  cost per 1,000     ${f(m['cost_per_1000'], '.2f')}")
    p50, p90 = f(m["latency_p50_s"], ".2f"), f(m["latency_p90_s"], ".2f")
    print(f"  latency            p50 {p50}s   p90 {p90}s")
    print(
        f"  replies citing     {f(m['citation_rate'], '.1%')};  actions {m['actions']}, "
        f"blocked {m['actions_blocked']}, safety {f(m['action_safety'], '.1%')}"
    )
    print(f"  spent this run     ${s.client.ledger.spent_usd:.4f}; summary saved to {out}")
    needed = ("accuracy", "macro_f1", "ece_calibrated", "cost_per_1000", "latency_p90_s")
    if m["errors"] == 0 and all(m[k] is not None for k in needed):
        print("PASS: accuracy, macro-F1, calibration error, cost per 1,000 and p90 latency printed")
        return 0
    print("FAIL: a metric is missing (errors, or no calibration yet)", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

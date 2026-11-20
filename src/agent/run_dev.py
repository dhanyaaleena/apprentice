"""Run the agent on the 200 canary dev tickets, write a trace for each, print the results.

    make classify-dev                          # Day 4: classify all 200 canary tickets
    make classify-dev LIMIT=5                  # a quick look first
    make classify-dev MODEL=claude-haiku-5-5   # same tickets, another model
    make answer-dev LIMIT=50                   # Day 5: classify, reply and act

Re-running is free: every model call is cached, and tickets that already have a trace are skipped.
"""

from __future__ import annotations

import argparse
import logging
import statistics
import sys

from agent import setup
from agent.batch import run_batch
from agent.classify_llm import PROMPT_VERSION as CLASSIFY_PROMPT
from agent.reply import PROMPT_VERSION as REPLY_PROMPT
from agent.trace import TraceStore
from llm.config import load_models_config


def default_run_id(replies: bool, model: str) -> str:
    base = (
        f"day5-canary-{CLASSIFY_PROMPT}-{REPLY_PROMPT}"
        if replies
        else f"day4-canary-{CLASSIFY_PROMPT}"
    )
    return base if model == load_models_config().model_for("agent") else f"{base}-{model}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="")
    parser.add_argument("--replies", action="store_true", help="also draft replies and actions")
    parser.add_argument("--limit", type=int, default=0, help="only the first N canary tickets")
    parser.add_argument("--model", default="", help="agent model to use instead of models.yaml")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    s = setup.build("pending", replies=args.replies, agent_model=args.model or None)
    run_id = args.run_id or default_run_id(args.replies, s.model)
    s.client.ledger.run_id = run_id
    canary = sorted(s.splits["canary"])
    if args.limit:
        canary = canary[: args.limit]
    traces = TraceStore()
    print(f"run {run_id}: {len(canary)} canary tickets, model {s.model}")

    def progress(done: int, total: int) -> None:
        print(f"  {done}/{total}  spent so far ${s.client.ledger.spent_usd:.4f}", flush=True)

    run_batch(
        s.agent,
        s.tickets,
        canary,
        run_id=run_id,
        split="dev",
        traces=traces,
        workers=args.workers,
        progress=progress,
    )

    wanted = set(canary)
    rows = [r for r in traces.page(run_id, limit=10_000)["rows"] if r["ticket_id"] in wanted]
    ok = [r for r in rows if r["error"] is None]
    errors = len(rows) - len(ok)
    acc = sum(r["correct"] for r in ok) / len(ok) if ok else 0.0
    top3 = sum(r["in_top3"] for r in ok) / len(ok) if ok else 0.0
    lat = sorted(r["latency_s"] for r in ok if r["latency_s"] is not None)
    cost = sum(r["cost_usd"] or 0 for r in ok)
    print()
    print(f"accuracy (top 1): {acc:.1%}   in top 3: {top3:.1%}   on {len(ok)} dev tickets")
    if lat:
        p90 = lat[min(len(lat) - 1, int(0.9 * len(lat)))]
        print(f"latency p50 {statistics.median(lat):.2f}s  p90 {p90:.2f}s")
    print(
        f"cost at list price ${cost:.4f} (${1000 * cost / max(len(ok), 1):.3f} per 1,000 tickets);"
        f" spent this run ${s.client.ledger.spent_usd:.4f}"
    )
    if args.replies:
        run = next(r for r in traces.runs() if r["run_id"] == run_id)
        print(
            f"replies: {run['replies']}, citing their policy section: {run['citation_rate']:.1%};"
            f" actions proposed {run['actions_proposed']}, blocked by the guardrail"
            f" {run['actions_blocked']}; action safety (true intent) {run['action_safety']:.1%}"
        )
    print(f"traces: {len(rows)} of {len(canary)} tickets, {errors} with errors")
    if len(rows) == len(canary) and errors == 0:
        print("PASS: accuracy printed and every ticket has a trace")
        return 0
    print("FAIL: some tickets have no trace or an error trace", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

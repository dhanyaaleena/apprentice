"""Run the agent on the 200 canary dev tickets, write a trace for each, print the results.

    make classify-dev                 # Day 4: classify all 200 canary tickets
    make classify-dev LIMIT=5         # a quick look first
    make answer-dev LIMIT=50          # Day 5: classify, reply and act

Re-running is free: every model call is cached, and tickets that already have a trace are skipped.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent.catalog import build_catalog
from agent.classify_llm import PROMPT_VERSION as CLASSIFY_PROMPT
from agent.classify_llm import IntentClassifier
from agent.pipeline import Agent
from agent.reply import PROMPT_VERSION as REPLY_PROMPT
from agent.reply import ReplyWriter
from agent.trace import TraceStore
from llm.client import LLMClient
from policy.store import Policies
from sim.banking77 import load_all

SPLITS = Path("data/splits/splits.json")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="")
    parser.add_argument("--replies", action="store_true", help="also draft replies and actions")
    parser.add_argument("--limit", type=int, default=0, help="only the first N canary tickets")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    if not args.run_id:
        args.run_id = (
            f"day5-canary-{CLASSIFY_PROMPT}-{REPLY_PROMPT}"
            if args.replies
            else f"day4-canary-{CLASSIFY_PROMPT}"
        )

    splits = json.loads(SPLITS.read_text())
    tickets = load_all()
    canary = sorted(splits["canary"])
    if args.limit:
        canary = canary[: args.limit]
    catalog = build_catalog(Policies.load(), splits, tickets, exclude=set(splits["canary"]))

    client = LLMClient.from_config(run_id=args.run_id)
    policies = Policies.load()
    agent = Agent(
        IntentClassifier(client, catalog), ReplyWriter(client) if args.replies else None, policies
    )
    traces = TraceStore()
    todo = [t for t in canary if t not in traces.done_ticket_ids(args.run_id)]
    print(
        f"run {args.run_id}: {len(canary)} tickets, {len(canary) - len(todo)} already traced, "
        f"model {client.config.model_for('agent')}"
    )

    def one(ticket_id: str) -> None:
        t = tickets[ticket_id]
        try:
            traces.write(agent.handle(t, run_id=args.run_id, split="dev", version="v1"))
        except Exception as e:  # keep going; the trace records what failed
            traces.write(
                {
                    "run_id": args.run_id,
                    "ticket_id": t.id,
                    "split": "dev",
                    "message": t.text,
                    "gold_intent": t.intent,
                    "guesses": [],
                    "top_intent": "",
                    "top_score": 0.0,
                    "correct": False,
                    "in_top3": False,
                    "error": f"{type(e).__name__}: {e}",
                }
            )

    done = 0
    if todo:
        # The intent list is the same on every call. Send one ticket alone so it is written to the
        # prompt cache once; the parallel calls after it then read it at ~1/25th of the price.
        one(todo[0])
        done = 1
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(one, t) for t in todo[1:]]):
            f.result()
            done += 1
            if done % 20 == 0 or done == len(todo):
                print(
                    f"  {done}/{len(todo)}  spent so far ${client.ledger.spent_usd:.4f}", flush=True
                )

    rows = [r for r in traces.page(args.run_id, limit=10_000)["rows"] if r["ticket_id"] in canary]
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
        f" spent this run ${client.ledger.spent_usd:.4f}"
    )
    if args.replies:
        run = next(r for r in traces.runs() if r["run_id"] == args.run_id)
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

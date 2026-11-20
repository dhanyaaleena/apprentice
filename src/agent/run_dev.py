"""Day 4 check: classify the 200 canary dev tickets, write a trace for each, print accuracy.

    make classify-dev                 # all 200 canary tickets
    make classify-dev LIMIT=5         # a quick look first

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
from agent.classify_llm import PROMPT_VERSION, IntentClassifier
from agent.trace import TraceStore
from llm.client import LLMClient
from policy.store import Policies
from sim.banking77 import load_all

SPLITS = Path("data/splits/splits.json")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=f"day4-canary-{PROMPT_VERSION}")
    parser.add_argument("--limit", type=int, default=0, help="only the first N canary tickets")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    splits = json.loads(SPLITS.read_text())
    tickets = load_all()
    canary = sorted(splits["canary"])
    if args.limit:
        canary = canary[: args.limit]
    catalog = build_catalog(Policies.load(), splits, tickets, exclude=set(splits["canary"]))

    client = LLMClient.from_config(run_id=args.run_id)
    classifier = IntentClassifier(client, catalog)
    traces = TraceStore()
    todo = [t for t in canary if t not in traces.done_ticket_ids(args.run_id)]
    print(
        f"run {args.run_id}: {len(canary)} tickets, {len(canary) - len(todo)} already traced, "
        f"model {client.config.model_for('agent')}"
    )

    def one(ticket_id: str) -> None:
        t = tickets[ticket_id]
        base = {
            "run_id": args.run_id,
            "ticket_id": t.id,
            "split": "dev",
            "message": t.text,
            "gold_intent": t.intent,
            "prompt_version": PROMPT_VERSION,
        }
        try:
            c = classifier.classify(t.text)
        except Exception as e:  # keep going; the trace records what failed
            traces.write(
                {
                    **base,
                    "guesses": [],
                    "top_intent": "",
                    "top_score": 0.0,
                    "correct": False,
                    "in_top3": False,
                    "error": f"{type(e).__name__}: {e}",
                }
            )
            return
        r = c.result
        traces.write(
            {
                **base,
                "guesses": [{"intent": g.intent, "score": g.score} for g in c.guesses],
                "top_intent": c.top.intent,
                "top_score": c.top.score,
                "correct": c.top.intent == t.intent,
                "in_top3": any(g.intent == t.intent for g in c.guesses),
                "model": r.model,
                "input_tokens": r.usage.input_tokens
                + r.usage.cache_read_input_tokens
                + r.usage.cache_creation_input_tokens,
                "output_tokens": r.usage.output_tokens,
                "cost_usd": r.cost_usd,
                "latency_s": r.latency_s,
                "cached": r.cached,
                "call_ids": [r.call_id] if r.call_id else [],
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
    print(f"traces: {len(rows)} of {len(canary)} tickets, {errors} with errors")
    if len(rows) == len(canary) and errors == 0:
        print("PASS: accuracy printed and every ticket has a trace")
        return 0
    print("FAIL: some tickets have no trace or an error trace", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

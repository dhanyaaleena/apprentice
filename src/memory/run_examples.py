"""Day 12 check: dev accuracy with and without retrieved examples.

    make examples-dev                 # corrections from the newest frozen simulation run

The example pool is the reviewer's corrections from a frozen stream run (the stream never
contains dev tickets, so nothing leaks). They're saved as a memory version for the experiment,
then the 200 canary dev tickets are classified with the 5 most similar corrections in the prompt
and compared, ticket by ticket, with the same tickets classified without them.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from agent import setup
from agent.batch import announce, run_batch
from agent.classify_llm import PROMPT_VERSION
from agent.trace import TraceStore
from memory.embed import Embedder
from memory.examples import ExampleIndex, corrections_from_labels
from memory.store import MemoryStore
from sim.reviewer import LabelStore


def frozen_source(traces: TraceStore, model: str) -> str | None:
    runs = [
        r["run_id"]
        for r in traces.runs()
        if r["run_id"].startswith("sim-frozen") and r["model"] == model
    ]
    full = [r for r in runs if "-full-" in r]
    return (full or runs or [None])[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="", help="stream run whose corrections to use")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    s = setup.build("pending", replies=False)
    traces, labels = TraceStore(), LabelStore()
    source = args.source or frozen_source(traces, s.model)
    if not source:
        print("no frozen simulation run to take corrections from", file=sys.stderr)
        return 1
    messages = {t: s.tickets[t].text for t in s.tickets}
    pool = corrections_from_labels(labels.labels(source), messages)
    canary = sorted(s.splits["canary"])
    assert not {e["ticket_id"] for e in pool} & set(canary), "dev tickets leaked into the pool"

    run_id = f"day12-canary-examples-k{args.k}-{PROMPT_VERSION}-{s.model}"
    store = MemoryStore.for_run(run_id)
    if not store.versions():
        store.live()
        store.create(examples=pool, parent=0, note=f"{len(pool)} corrections from {source}")
        store.set_live(1, reason="Day 12 experiment")
    memory = store.live()
    s.agent.memory, s.agent.examples_per_ticket = memory, args.k
    s.agent.index = ExampleIndex(memory.examples, Embedder())
    s.client.ledger.run_id = run_id
    print(
        f"example pool: {len(memory.examples)} corrections from {source}; "
        f"memory v{memory.version} of {run_id}"
    )
    announce(traces, s.model, False, canary, run_id, s.client.ledger.budget_usd)
    run_batch(
        s.agent,
        s.tickets,
        canary,
        run_id=run_id,
        split="dev",
        traces=traces,
        progress=lambda d, n: print(f"  {d}/{n}  spent ${s.client.ledger.spent_usd:.4f}"),
    )

    base_id = f"day4-canary-{PROMPT_VERSION}-{s.model}"
    without = {r["ticket_id"]: r for r in traces.page(base_id, limit=10_000)["rows"]}
    with_ex = {r["ticket_id"]: r for r in traces.page(run_id, limit=10_000)["rows"]}
    both = [
        t
        for t in canary
        if t in without
        and t in with_ex
        and without[t]["error"] is None
        and with_ex[t]["error"] is None
    ]
    if not both:
        print(f"no 'without examples' run to compare with ({base_id}); run make classify-dev")
        return 1
    acc_w = sum(with_ex[t]["correct"] for t in both) / len(both)
    acc_wo = sum(without[t]["correct"] for t in both) / len(both)
    fixed = [t for t in both if with_ex[t]["correct"] and not without[t]["correct"]]
    broke = [t for t in both if without[t]["correct"] and not with_ex[t]["correct"]]
    cost_w = sum(with_ex[t]["cost_usd"] or 0 for t in both)
    cost_wo = sum(without[t]["cost_usd"] or 0 for t in both)
    print(f"\n{len(both)} dev tickets, {s.model}")
    print(f"  without examples  {acc_wo:.1%}   ${1000 * cost_wo / len(both):.3f} per 1,000")
    print(f"  with {args.k} examples   {acc_w:.1%}   ${1000 * cost_w / len(both):.3f} per 1,000")
    print(
        f"  change            {100 * (acc_w - acc_wo):+.1f} points: {len(fixed)} fixed, "
        f"{len(broke)} newly wrong"
    )
    pairs = Counter((s.tickets[t].intent, without[t]["top_intent"]) for t in fixed)
    for (gold, was), n in pairs.most_common(5):
        print(f"    fixed {n}x: {gold} (was {was})")
    print(f"spent ${s.client.ledger.spent_usd:.4f}")
    print("PASS: dev accuracy with and without examples compared")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

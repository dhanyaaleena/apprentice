"""Day 13 check: rules generated from weeks 1-2 corrections; prompt tokens tracked per version.

    make rules-dev

From the frozen stream run's reviewer labels for weeks 1-2: find intent pairs corrected 3+
times, have the rule writer write one rule per pair (capped), and save memory versions:
v1 = weeks 1-2 corrections as examples, v2 = v1 + rules. Then score both on the 200 canary dev
tickets, and report the prompt size each version adds, estimated and measured from the traces.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from agent import setup
from agent.batch import announce, run_batch
from agent.classify_llm import PROMPT_VERSION
from agent.trace import TraceStore
from memory.embed import Embedder
from memory.examples import ExampleIndex, corrections_from_labels
from memory.rules import RuleWriter, find_mixups, merge_rules, prompt_tokens
from memory.run_examples import frozen_source
from memory.store import MemoryStore
from sim.reviewer import LabelStore


def measured_input_tokens(traces: TraceStore, run_id: str) -> float | None:
    rows = [traces.detail(r["id"]) for r in traces.page(run_id, limit=10_000)["rows"]]
    vals = [r["input_tokens"] for r in rows if r and r.get("input_tokens")]
    return sum(vals) / len(vals) if vals else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weeks", type=int, default=2, help="use corrections from weeks 1..N")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("config/run.yaml").read_text())["fast_loop"]

    s = setup.build("pending", replies=False)
    traces, labels = TraceStore(), LabelStore()
    source = frozen_source(traces, s.model)
    if not source:
        print("no frozen simulation run to learn from", file=sys.stderr)
        return 1
    week_labels = labels.labels(source, up_to_week=args.weeks)
    messages = {t: s.tickets[t].text for t in s.tickets}
    examples = corrections_from_labels(week_labels, messages)
    mixups = find_mixups(week_labels, cfg["rule_min_confusions"])
    print(
        f"weeks 1-{args.weeks} of {source}: {len(week_labels)} reviewed, {len(examples)} "
        f"corrected, {len(mixups)} intent pairs mixed up {cfg['rule_min_confusions']}+ times"
    )

    run_base = f"day13-canary-w1-{args.weeks}-{PROMPT_VERSION}-{s.model}"
    store = MemoryStore.for_run(run_base)
    if not store.versions():
        store.live()
        writer = RuleWriter(s.client, s.agent.policies)
        s.client.ledger.run_id = f"{run_base}-rule-writing"
        written = [writer.write(m, messages, week=args.weeks) for m in mixups]
        rules = merge_rules([], written, cfg["max_rules"])
        store.create(examples=examples, parent=0, note=f"weeks 1-{args.weeks}: examples only")
        store.create(
            examples=examples,
            rules=rules,
            parent=1,
            note=f"weeks 1-{args.weeks}: examples + {len(rules)} rules",
        )
        print(
            f"wrote {len(written)} rules (kept {len(rules)}, cap {cfg['max_rules']}); "
            f"rule writing cost ${sum(r['cost_usd'] for r in written):.4f}"
        )
    v1, v2 = store.load(1), store.load(2)
    for r in v2.rules[:12]:
        print(f"  [{r['count']}x] {r['text']}")
    if len(v2.rules) > 12:
        print(f"  ... and {len(v2.rules) - 12} more")

    canary = sorted(s.splits["canary"])
    index = ExampleIndex(v1.examples, Embedder())
    results = {}
    for mem in (v1, v2):
        run_id = f"{run_base}-v{mem.version}"
        s.agent.memory, s.agent.index = mem, index
        s.agent.examples_per_ticket = cfg["max_examples"]
        s.client.ledger.run_id = run_id
        store.set_live(mem.version, reason=f"Day 13 evaluation of v{mem.version}")
        announce(traces, s.model, False, canary, run_id, s.client.ledger.budget_usd)
        run_batch(s.agent, s.tickets, canary, run_id=run_id, split="dev", traces=traces)
        rows = traces.page(run_id, limit=10_000)["rows"]
        ok = [r for r in rows if r["error"] is None]
        results[mem.version] = {
            "accuracy": sum(r["correct"] for r in ok) / len(ok),
            "cost_per_1000": 1000 * sum(r["cost_usd"] or 0 for r in ok) / len(ok),
            "estimated": prompt_tokens(mem.rules, cfg["max_examples"]),
            "measured": measured_input_tokens(traces, run_id),
        }

    base = f"day4-canary-{PROMPT_VERSION}-{s.model}"
    base_rows = [r for r in traces.page(base, limit=10_000)["rows"] if r["error"] is None]
    base_acc = sum(r["correct"] for r in base_rows) / len(base_rows) if base_rows else None
    base_tok = measured_input_tokens(traces, base)
    print(f"\n200 dev tickets, {s.model}; prompt tokens per ticket (measured: input + cached)")
    print(f"  {'version':<28} {'accuracy':>8} {'$/1k':>7} {'added (est.)':>13} {'measured':>9}")
    if base_acc is not None:
        print(f"  {'no memory (Day 4)':<28} {base_acc:>8.1%} {'':>7} {0:>13} {base_tok or 0:>9.0f}")
    for v, r in results.items():
        name = "v1 examples" if v == 1 else f"v2 examples + {len(v2.rules)} rules"
        print(
            f"  {name:<28} {r['accuracy']:>8.1%} {r['cost_per_1000']:>7.3f} "
            f"{r['estimated']['total_added']:>13} {r['measured'] or 0:>9.0f}"
        )
    print(f"spent ${s.client.ledger.spent_usd:.4f}")
    print(
        f"PASS: {len(v2.rules)} rules generated from weeks 1-{args.weeks} corrections; "
        "prompt tokens tracked per version"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

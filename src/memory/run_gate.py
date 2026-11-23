"""Run the regression gate on Day 13's memory: v1 (examples) live, v2 (examples + rules) proposed.

    make gate-dev

The regression set comes from weeks 1-2 reviewer labels of the frozen stream run; the canary is
the 200 dev tickets. The decision, and why, is logged in the memory's gate_log.jsonl and shown on
the dashboard's Memory tab.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

from agent import setup
from agent.classify_llm import PROMPT_VERSION
from agent.predict import MemoryPredictor
from agent.trace import TraceStore
from memory.embed import Embedder
from memory.gate import GatePolicy, gate
from memory.run_examples import frozen_source
from memory.store import MemoryStore
from sim.reviewer import LabelStore


def main() -> int:
    cfg = yaml.safe_load(Path("config/run.yaml").read_text())["fast_loop"]
    s = setup.build("pending", replies=False)
    run_id = f"day13-canary-w1-2-{PROMPT_VERSION}-{s.model}"
    store = MemoryStore.for_run(run_id)
    if len(store.versions()) < 3:
        print("run `make rules-dev` first (it builds v1 and v2)", file=sys.stderr)
        return 1
    source = frozen_source(TraceStore(), s.model)
    labels = LabelStore().labels(source, up_to_week=2)
    canary = {t: s.tickets[t].intent for t in s.splits["canary"]}

    store.rollback(1, reason="Day 14: start the gate demo from v1 (examples only)")
    s.client.ledger.run_id = f"{run_id}-gate"
    predict = MemoryPredictor(
        s.agent.classifier, s.tickets, Embedder(), examples_per_ticket=cfg["max_examples"]
    )
    policy = GatePolicy.from_config(cfg)
    print(
        f"gate: candidate v2 ({len(store.load(2).rules)} rules) against live v1; "
        f"{len(labels)} reviewed tickets from weeks 1-2, {len(canary)} canary tickets; "
        f"budget ${s.client.ledger.budget_usd:.2f}"
    )
    result = gate(store, 2, labels=labels, canary=canary, predict=predict, policy=policy)
    print(f"\n{'ACCEPTED' if result.accepted else 'REJECTED'}: {result.reason}")
    print(
        f"  regression: {result.regression_tickets} tickets v1 gets right; v2 keeps "
        f"{result.regression_kept:.1%} (needs {policy.keep_rate:.0%})"
    )
    print(
        f"  canary: v1 {result.canary_current:.1%}, v2 {result.canary_candidate:.1%} "
        f"(may drop at most {100 * policy.canary_max_drop:.0f} point)"
    )
    for b in result.broken[:8]:
        print(f"    broke {b['ticket_id']}: right {b['right']}, v2 said {b['candidate_said']}")
    print(f"  live memory now v{store.live_version()}; spent ${s.client.ledger.spent_usd:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

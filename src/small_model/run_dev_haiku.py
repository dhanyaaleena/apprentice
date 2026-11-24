"""Haiku's answers on the dev tickets it hasn't classified yet (Day 20, routing guard).

    make dev-haiku

The router's per-intent guard needs, per intent, how often Haiku and the small model are right.
600 dev tickets (~8 per intent) were too few; with all 2,003 there are ~26 per intent. Classify
only, same prompt as the other Haiku runs; every ticket is traced. About $0.19.
"""

from __future__ import annotations

import json
from pathlib import Path

from agent import setup
from agent.batch import announce, run_batch
from agent.classify_llm import PROMPT_VERSION
from agent.trace import TraceStore
from small_model.run_router import DEV_HAIKU_RUNS

ROOT = Path(__file__).resolve().parents[2]


def run_id(model: str) -> str:
    return f"dev-rest-{PROMPT_VERSION}-{model}"


def main() -> int:
    s = setup.build("pending", replies=False)
    rid = run_id(s.model)
    s.client.ledger.run_id = rid
    traces = TraceStore()
    have = {
        r["ticket_id"]
        for run in DEV_HAIKU_RUNS
        for r in traces.page(run, limit=10_000)["rows"]
        if r["error"] is None
    }
    dev = sorted(json.loads((ROOT / "data/splits/splits.json").read_text())["dev"])
    todo = [t for t in dev if t not in have]
    print(f"{len(dev)} dev tickets; Haiku already answered {len(have)}; classifying {len(todo)}")
    announce(traces, s.model, False, todo, rid, s.client.ledger.budget_usd)
    run_batch(s.agent, s.tickets, todo, run_id=rid, split="dev", traces=traces)
    done = [r for r in traces.page(rid, limit=10_000)["rows"] if r["error"] is None]
    print(
        f"{len(done)} answered in {rid}: {100 * sum(r['correct'] for r in done) / len(done):.1f}% "
        f"right; spent ${s.client.ledger.spent_usd:.4f}"
    )
    return 0 if len(done) == len(todo) else 1


if __name__ == "__main__":
    raise SystemExit(main())

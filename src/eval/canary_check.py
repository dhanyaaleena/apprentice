"""CI canary check (Day 25): the agent still classifies a fixed slice of the canary tickets well.

    make canary-check            # needs ANTHROPIC_API_KEY; ~50 Haiku calls, about $0.01

Classifies the first `eval.ci_canary.tickets` canary tickets (sorted, so always the same) with the
current prompt and model, and fails if accuracy is below `eval.ci_canary.min_accuracy`. With no
API key it says so and exits 0, so pull requests from forks (which get no secrets) still pass the
unit tests. A hard budget cap applies.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    cfg = yaml.safe_load((ROOT / "config/run.yaml").read_text())["eval"]["ci_canary"]
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("canary check skipped: no ANTHROPIC_API_KEY (e.g. a pull request from a fork)")
        return 0
    from agent import setup
    from agent.batch import run_batch
    from agent.trace import TraceStore

    os.environ.setdefault("BUDGET_USD", str(cfg["budget_usd"]))
    s = setup.build("pending", replies=False)
    run_id = f"ci-canary-{s.model}"
    s.client.ledger.run_id = run_id
    ids = sorted(s.splits["canary"])[: int(cfg["tickets"])]
    traces = TraceStore()
    run_batch(s.agent, s.tickets, ids, run_id=run_id, split="dev", traces=traces)
    rows = [r for r in traces.page(run_id, limit=10_000)["rows"] if r["error"] is None]
    if len(rows) < len(ids):
        print(f"FAIL: only {len(rows)} of {len(ids)} canary tickets classified", file=sys.stderr)
        return 1
    acc = sum(r["correct"] for r in rows) / len(rows)
    need = float(cfg["min_accuracy"])
    verdict = "PASS" if acc >= need else "FAIL"
    print(
        f"{verdict}: canary accuracy {100 * acc:.1f}% on {len(rows)} tickets "
        f"(needs {100 * need:.0f}%); spent ${s.client.ledger.spent_usd:.4f}"
    )
    return 0 if acc >= need else 1


if __name__ == "__main__":
    raise SystemExit(main())

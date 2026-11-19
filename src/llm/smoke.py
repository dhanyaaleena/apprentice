"""Day 1 check: a test call logs tokens and cost, and repeating it hits the cache.

    make smoke
"""

from __future__ import annotations

import logging
import sys

from llm.client import LLMClient

PROMPT = (
    "A bank customer wrote: 'I ordered a new card two weeks ago and it still hasn't come.' "
    "In five words or fewer, what do they want?"
)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    client = LLMClient.from_config(ledger_path="runs/smoke/calls.jsonl")

    first = client.complete(PROMPT, role="agent", max_tokens=1024, effort="low")
    second = client.complete(PROMPT, role="agent", max_tokens=1024, effort="low")

    print(f"\nreply: {first.text.strip()}")
    for name, r in (("call 1", first), ("call 2", second)):
        print(
            f"{name}: model={r.model} in={r.usage.input_tokens} out={r.usage.output_tokens} "
            f"cost=${r.cost_usd:.6f} latency={r.latency_s:.2f}s cached={r.cached}"
        )
    print(f"ledger: {client.ledger.summary()}")

    if not second.cached:
        print("FAIL: the repeated call did not hit the cache", file=sys.stderr)
        return 1
    print("PASS: tokens and cost logged; the repeated call was served from the cache")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

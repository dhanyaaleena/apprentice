"""Synthetic training data: Haiku rewords messages a reviewer labelled (fine-tuning study, run 2).

Only reviewer-labelled rows on the `train` side of a weekly set are reworded: never the
calibration holdout, never dev or eval, never a Haiku-labelled row (its label may be wrong).
Each rewording keeps the reviewer's label. Rewordings identical to their source, to each other,
or to any held-out message are dropped.

    make augment                 # week 8 of the full frozen run, 3 rewordings each

The result is written once to data/augment/<run>/week{n}-rewrites-v1.parquet with a row hash;
every call goes through LLMClient (cached, budgeted, stored in runs/calls.db).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from llm.client import BudgetExceeded, LLMClient
from small_model.dataset import read, rows_hash

ROOT = Path(__file__).resolve().parents[2]
PROMPT_VERSION = "rewrites-v1"

INSTRUCTIONS = """\
You help build training data for a bank's customer-support intent classifier. For each customer \
message you get, write {n} new messages a different customer might send with the SAME intent and \
meaning. Vary wording, length, tone and grammar the way real customers do (casual, terse, \
polite, typos now and then). Do not add facts that would change the intent, do not answer the \
message, and do not copy it. Return them under the message's id."""


def schema(n: int) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "rewrites": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["id", "rewrites"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["items"],
        "additionalProperties": False,
    }


def sources(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows that may be reworded: reviewer labels on the train side only."""
    return [r for r in rows if r["source"] == "reviewer" and r["split"] == "train"]


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def clean(
    src: dict[str, Any], rewrites: Sequence[str], held_out: set[str], seen: set[str]
) -> list[dict[str, Any]]:
    out = []
    for k, text in enumerate(rewrites):
        t = " ".join(str(text).split())
        key = norm(t)
        if not t or key == norm(src["text"]) or key in held_out or key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "ticket_id": f"{src['ticket_id']}-r{k + 1}",
                "text": t,
                "label": src["label"],
                "source": "rewrite",
                "week": src["week"],
                "confidence": None,
                "split": "train",
            }
        )
    return out


class Rewriter:
    def __init__(self, client: LLMClient, n: int = 3, batch: int = 10, workers: int = 8):
        self.client, self.n, self.batch, self.workers = client, n, batch, workers

    def _call(self, chunk: list[dict[str, Any]]) -> dict[str, list[str]]:
        body = "\n".join(
            json.dumps({"id": r["ticket_id"], "intent": r["label"], "message": r["text"]})
            for r in chunk
        )
        result = self.client.complete(
            [{"role": "user", "content": body}],
            role="augmenter",
            system=[
                {
                    "type": "text",
                    "text": INSTRUCTIONS.format(n=self.n),
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            max_tokens=4000,
            output_config={"format": {"type": "json_schema", "schema": schema(self.n)}},
        )
        if result.stop_reason in ("refusal", "max_tokens"):
            return {}
        # the API can't enforce the list length; the instructions ask for n, keep at most n
        return {i["id"]: i["rewrites"][: self.n] for i in json.loads(result.text)["items"]}

    def run(self, srcs: list[dict[str, Any]]) -> tuple[dict[str, list[str]], bool]:
        """Returns ({ticket_id: rewrites}, stopped_on_budget)."""
        chunks = [srcs[i : i + self.batch] for i in range(0, len(srcs), self.batch)]
        got: dict[str, list[str]] = {}
        stopped = False
        if not chunks:
            return got, stopped
        got.update(self._call(chunks[0]))  # warm the cached instructions first

        def one(chunk):
            try:
                return self._call(chunk)
            except BudgetExceeded:
                return None

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for res in pool.map(one, chunks[1:]):
                if res is None:
                    stopped = True
                else:
                    got.update(res)
        return got, stopped


def out_path(run_id: str, week: int) -> Path:
    return ROOT / "data" / "augment" / run_id / f"week{week}-{PROMPT_VERSION}.parquet"


def load(run_id: str, week: int) -> list[dict[str, Any]]:
    path = out_path(run_id, week)
    if not path.exists():
        raise SystemExit(f"no rewrites at {path}: run `make augment` first")
    return read(path)


def main() -> int:
    from agent import setup
    from small_model.dataset import TrainSetStore
    from small_model.run_dataset import DEFAULT_RUN

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=DEFAULT_RUN)
    parser.add_argument("--week", type=int, default=8)
    parser.add_argument("--n", type=int, default=3)
    args = parser.parse_args()
    path = out_path(args.run, args.week)
    if path.exists():
        rows = read(path)
        print(
            f"{path.relative_to(ROOT)} already exists: {len(rows)} rewrites, "
            f"sha256 {rows_hash(rows)[:16]} (written once; not rebuilt)"
        )
        return 0
    ts = next(
        s
        for s in TrainSetStore().sets(args.run)
        if s["week"] == args.week and s["variant"] == "full"
    )
    rows = read(ROOT / ts["path"])
    srcs = sources(rows)
    splits = json.loads((ROOT / "data/splits/splits.json").read_text())
    s = setup.build("pending", replies=False)
    held = {
        norm(s.tickets[t].text)
        for k in ("dev", "canary", "eval_weekly", "eval_full")
        for t in splits[k]
    }
    s.client.ledger.run_id = f"augment-{args.run}-week{args.week}-{PROMPT_VERSION}"
    est = len(srcs) / 10 * (700 * 0.10 + 1100 * 0.50) / 1e6
    print(
        f"rewording {len(srcs)} reviewer-labelled training messages x{args.n} with Haiku: "
        f"about ${est:.2f} (budget ${s.client.ledger.budget_usd:.2f}); cached calls are free"
    )
    got, stopped = Rewriter(s.client, n=args.n).run(srcs)
    seen = {norm(r["text"]) for r in rows}
    out = []
    for src in srcs:
        out += clean(src, got.get(src["ticket_id"], []), held, seen)
    if stopped or len(got) < len(srcs):
        print(
            f"only {len(got)} of {len(srcs)} messages were reworded"
            + (" (budget reached)" if stopped else "")
            + "; nothing written, re-run to resume",
            file=sys.stderr,
        )
        return 1
    out.sort(key=lambda r: r["ticket_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(out), path)
    digest = rows_hash(out)
    (path.with_suffix(".json")).write_text(
        json.dumps(
            {
                "rows": len(out),
                "sources": len(srcs),
                "per_source": args.n,
                "sha256": digest,
                "prompt": PROMPT_VERSION,
                "spent_usd": s.client.ledger.spent_usd,
            },
            indent=1,
        )
    )
    print(
        f"wrote {len(out)} rewrites ({len(srcs) * args.n - len(out)} dropped as duplicates or "
        f"held-out copies) to {path.relative_to(ROOT)}; sha256 {digest[:16]}; "
        f"spent ${s.client.ledger.spent_usd:.4f}"
    )
    for r in out[:6]:
        src = next(x for x in srcs if r["ticket_id"].startswith(x["ticket_id"] + "-"))
        print(f"  [{r['label']}] {src['text']!r} -> {r['text']!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

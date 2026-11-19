"""Build the committed splits (PLAN.md, "Scope and data"). Deterministic: same input, same output.

    make splits    # writes data/splits/splits.json

- Stream: 8,000 train tickets (after a seeded shuffle) in 8 weeks of 1,000.
- Drift 1: 10 intents, picked with the same seed, never appear in weeks 1-4. Weeks 1-4 take only
  non-drift tickets; weeks 5-8 get the rest of the stream, drift tickets included, shuffled.
- Dev: the other 2,003 train tickets. Prompt work and threshold tuning only, never learning.
- Canary: a fixed 200 of dev, for the fast loop's regression gate.
- Eval: all 3,080 test tickets, plus a fixed 1,000 sample scored every week.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import yaml

from sim.banking77 import EXPECTED_ROWS, FILES, N_INTENTS, Ticket, download, load

SPLITS_PATH = Path("data/splits/splits.json")


def build_splits(train: list[Ticket], test: list[Ticket], cfg: dict[str, Any]) -> dict[str, Any]:
    s, e = cfg["stream"], cfg["eval"]
    rng = random.Random(s["shuffle_seed"])
    weeks, per_week = s["weeks"], s["tickets_per_week"]
    drift_week = s["drift_intents_week"]
    stream_size = weeks * per_week

    intents = sorted({t.intent for t in train})
    drift = sorted(rng.sample(intents, s["drift_intents"]))

    shuffled = sorted(train, key=lambda t: t.id)
    rng.shuffle(shuffled)
    stream, dev = shuffled[:stream_size], shuffled[stream_size:]
    if len(dev) != s["dev_size"]:
        raise ValueError(f"dev has {len(dev)} tickets, config says {s['dev_size']}")

    drift_set = set(drift)
    early = [t for t in stream if t.intent not in drift_set]
    n_early = (drift_week - 1) * per_week
    if len(early) < n_early:
        raise ValueError("not enough non-drift tickets to fill the weeks before the drift")
    late = early[n_early:] + [t for t in stream if t.intent in drift_set]
    early = early[:n_early]
    rng.shuffle(late)
    ordered = early + late
    stream_weeks = {
        str(w + 1): [t.id for t in ordered[w * per_week : (w + 1) * per_week]] for w in range(weeks)
    }

    dev_ids = [t.id for t in dev]
    canary = sorted(rng.sample(dev_ids, e["canary_size"]))
    test_ids = [t.id for t in test]
    eval_weekly = sorted(rng.sample(test_ids, e["weekly_sample"]))

    return {
        "source": {"dataset": "PolyAI/banking77", "sha256": FILES},
        "config": {"stream": s, "eval": e},
        "drift_intents": drift,
        "stream_weeks": stream_weeks,
        "dev": sorted(dev_ids),
        "canary": canary,
        "eval_weekly": eval_weekly,
        "eval_full": test_ids,
    }


def counts(splits: dict[str, Any], tickets: dict[str, Ticket]) -> dict[str, Any]:
    """The numbers the Scope table promises, computed from the split file."""
    drift = set(splits["drift_intents"])
    weeks = {
        w: {
            "tickets": len(ids),
            "drift_tickets": sum(tickets[i].intent in drift for i in ids),
            "intents": len({tickets[i].intent for i in ids}),
        }
        for w, ids in splits["stream_weeks"].items()
    }
    return {
        "stream": sum(len(ids) for ids in splits["stream_weeks"].values()),
        "weeks": weeks,
        "dev": len(splits["dev"]),
        "canary": len(splits["canary"]),
        "eval_weekly": len(splits["eval_weekly"]),
        "eval_full": len(splits["eval_full"]),
        "drift_intents": len(drift),
        "intents": len({t.intent for t in tickets.values()}),
    }


def check(
    splits: dict[str, Any],
    tickets: dict[str, Ticket],
    *,
    train_size: int = EXPECTED_ROWS["train"],
    test_size: int = EXPECTED_ROWS["test"],
    n_intents: int = N_INTENTS,
) -> list[str]:
    """Every promise from PLAN.md that the splits must keep. Returns the broken ones."""
    cfg = splits["config"]
    s, e = cfg["stream"], cfg["eval"]
    c = counts(splits, tickets)
    problems = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            problems.append(msg)

    stream_ids = [i for ids in splits["stream_weeks"].values() for i in ids]
    need(c["stream"] == s["weeks"] * s["tickets_per_week"], f"stream has {c['stream']} tickets")
    need(all(w["tickets"] == s["tickets_per_week"] for w in c["weeks"].values()), "uneven weeks")
    need(c["dev"] == s["dev_size"], f"dev has {c['dev']} tickets")
    need(c["canary"] == e["canary_size"], f"canary has {c['canary']} tickets")
    need(c["eval_weekly"] == e["weekly_sample"], f"weekly eval has {c['eval_weekly']} tickets")
    need(c["eval_full"] == test_size, f"eval has {c['eval_full']} tickets")
    need(c["drift_intents"] == s["drift_intents"], "wrong number of drift intents")
    need(c["intents"] == n_intents, f"{c['intents']} intents, expected {n_intents}")

    train_ids = set(stream_ids) | set(splits["dev"])
    need(len(set(stream_ids)) == len(stream_ids), "a stream ticket appears twice")
    need(not set(stream_ids) & set(splits["dev"]), "stream and dev overlap")
    need(len(train_ids) == train_size, "stream + dev don't cover the train set")
    need(all(i.startswith("train-") for i in train_ids), "test tickets leaked into training data")
    need(all(i.startswith("test-") for i in splits["eval_full"]), "train tickets in eval")
    need(set(splits["canary"]) <= set(splits["dev"]), "canary is not inside dev")
    need(set(splits["eval_weekly"]) <= set(splits["eval_full"]), "weekly eval not inside eval")
    for w, info in c["weeks"].items():
        if int(w) < s["drift_intents_week"]:
            need(info["drift_tickets"] == 0, f"week {w} contains drift intents")
    late = [
        info["drift_tickets"] for w, info in c["weeks"].items() if int(w) >= s["drift_intents_week"]
    ]
    need(all(n > 0 for n in late), "a week after the drift has no drift tickets")
    return problems


def main() -> int:
    cfg = yaml.safe_load(Path("config/run.yaml").read_text())
    download()
    train, test = load("train"), load("test")
    splits = build_splits(train, test, cfg)
    tickets = {t.id: t for t in train + test}
    problems = check(splits, tickets)
    if problems:
        for p in problems:
            print(f"FAIL: {p}")
        return 1

    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLITS_PATH.write_text(json.dumps(splits, indent=1) + "\n")
    c = counts(splits, tickets)
    print(f"wrote {SPLITS_PATH}")
    print(
        f"stream {c['stream']} ({len(c['weeks'])} weeks) · dev {c['dev']} · canary {c['canary']}"
        f" · eval {c['eval_full']} (weekly sample {c['eval_weekly']}) · {c['intents']} intents"
    )
    print(
        f"drift intents (from week {cfg['stream']['drift_intents_week']}): "
        + ", ".join(splits["drift_intents"])
    )
    for w, info in c["weeks"].items():
        print(
            f"  week {w}: {info['tickets']} tickets, {info['drift_tickets']} drift, "
            f"{info['intents']} intents"
        )
    print("PASS: counts match the Scope table and every split rule holds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

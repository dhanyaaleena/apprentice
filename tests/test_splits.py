"""Split rules from PLAN.md. Synthetic tickets keep these fast and offline; the last test checks the
committed splits.json against the real data when it has been downloaded (`make data`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sim.banking77 import RAW_DIR, Ticket, load_all
from sim.splits import build_splits, check, counts

REPO = Path(__file__).resolve().parents[1]

CFG = {
    "stream": {
        "shuffle_seed": 42,
        "weeks": 4,
        "tickets_per_week": 40,
        "dev_size": 40,
        "drift_intents": 2,
        "drift_intents_week": 3,
        "policy_v2_week": 4,
    },
    "eval": {"weekly_sample": 20, "canary_size": 10},
}
N_INTENTS = 8


def fake_data() -> tuple[list[Ticket], list[Ticket]]:
    train = [Ticket(f"train-{i:05d}", f"msg {i}", f"intent_{i % N_INTENTS}") for i in range(200)]
    test = [Ticket(f"test-{i:05d}", f"q {i}", f"intent_{i % N_INTENTS}") for i in range(50)]
    return train, test


def build() -> tuple[dict, dict[str, Ticket]]:
    train, test = fake_data()
    return build_splits(train, test, CFG), {t.id: t for t in train + test}


def test_same_input_gives_identical_splits():
    a, _ = build()
    b, _ = build()
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_input_order_does_not_matter():
    train, test = fake_data()
    a = build_splits(train, test, CFG)
    b = build_splits(list(reversed(train)), test, CFG)
    assert a["stream_weeks"] == b["stream_weeks"] and a["dev"] == b["dev"]


def test_counts_and_containment():
    splits, tickets = build()
    c = counts(splits, tickets)
    assert c["stream"] == 160 and all(w["tickets"] == 40 for w in c["weeks"].values())
    assert c["dev"] == 40 and c["canary"] == 10 and c["eval_weekly"] == 20
    assert set(splits["canary"]) <= set(splits["dev"])
    stream = {i for ids in splits["stream_weeks"].values() for i in ids}
    assert not stream & set(splits["dev"])
    assert len(stream | set(splits["dev"])) == 200


def test_drift_intents_only_appear_from_the_drift_week():
    splits, tickets = build()
    drift = set(splits["drift_intents"])
    assert len(drift) == 2
    for week, ids in splits["stream_weeks"].items():
        n = sum(tickets[i].intent in drift for i in ids)
        assert (n == 0) if int(week) < 3 else (n > 0), f"week {week}: {n} drift tickets"


def test_check_passes_on_good_splits_and_catches_a_leak():
    splits, tickets = build()
    sizes = {"train_size": 200, "test_size": 50, "n_intents": N_INTENTS}
    assert check(splits, tickets, **sizes) == []
    leaked = {**splits, "dev": splits["dev"] + [splits["stream_weeks"]["1"][0]]}
    assert any("overlap" in p for p in check(leaked, tickets, **sizes))
    drifted = dict(splits)
    drifted["stream_weeks"] = {**splits["stream_weeks"]}
    a_drift_ticket = next(
        i for i in splits["stream_weeks"]["3"] if tickets[i].intent in splits["drift_intents"]
    )
    drifted["stream_weeks"]["1"] = [a_drift_ticket] + splits["stream_weeks"]["1"][1:]
    assert any("week 1 contains drift" in p for p in check(drifted, tickets, **sizes))


@pytest.mark.skipif(not (REPO / RAW_DIR / "train.csv").exists(), reason="run `make data` first")
def test_committed_splits_match_the_scope_table():
    splits = json.loads((REPO / "data/splits/splits.json").read_text())
    tickets = load_all(REPO / RAW_DIR)
    assert check(splits, tickets) == []
    c = counts(splits, tickets)
    assert (c["stream"], c["dev"], c["eval_full"], c["intents"]) == (8000, 2003, 3080, 77)

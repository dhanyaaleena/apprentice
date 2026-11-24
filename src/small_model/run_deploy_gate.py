"""Day 20: walk the weekly small models through the deploy gate. Local, free.

    make deploy-gate

Week by week, the router built on Day 19 (the configured small model) is the candidate; the
current system is whatever is live (at first nothing: Haiku answers every ticket). Both are
scored on the 1,000 weekly-eval tickets: the small model where the router lets it answer, Haiku's
recorded answers elsewhere, costs from the recorded call prices. Then a deliberately weaker real
model (the baseline trained on reviewer labels only) is put through the gate against the live
one. Every candidate gets a model card; every decision is logged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from agent.trace import TraceStore
from memory.embed import Embedder
from sim.banking77 import load_all
from small_model.dataset import TrainSetStore
from small_model.deploy_gate import (
    NONE,
    GateLog,
    GatePolicy,
    LivePointer,
    SystemScore,
    decide,
    score_system,
    write_card,
)
from small_model.router import (
    Router,
    SmallModel,
    apply_temperature,
    choose_threshold,
    fit_temperature,
)
from small_model.run_dataset import DEFAULT_RUN
from small_model.run_router import call_costs, dev_slice, small_model

ROOT = Path(__file__).resolve().parents[2]
HAIKU_EVAL = "eval-frozen-classify-v1-reply-v1-claude-haiku-5-5"


class Scorer:
    def __init__(self, run: str):
        self.run = run
        splits = json.loads((ROOT / "data/splits/splits.json").read_text())
        tickets = load_all()
        rows = {r["ticket_id"]: r for r in TraceStore().page(HAIKU_EVAL, limit=10_000)["rows"]}
        self.ids = sorted(splits["eval_weekly"])
        missing = [t for t in self.ids if t not in rows or rows[t]["error"]]
        if missing:
            raise SystemExit(f"Haiku has no answer for {len(missing)} eval tickets")
        self.texts = [tickets[t].text for t in self.ids]
        self.gold = [tickets[t].intent for t in self.ids]
        self.haiku = [rows[t]["top_intent"] for t in self.ids]
        self.classify_cost, self.reply_cost = call_costs(run)

    def score(self, name: str, router: Router | None, sm: SmallModel | None) -> SystemScore:
        if router is None:
            return score_system(
                name,
                self.gold,
                self.haiku,
                None,
                None,
                classify_cost=self.classify_cost,
                reply_cost=self.reply_cost,
            )
        dec = router.decide(sm, self.ids, self.texts)
        return score_system(
            name,
            self.gold,
            self.haiku,
            [d["use_small"] for d in dec],
            [d["intent"] for d in dec],
            classify_cost=self.classify_cost,
            reply_cost=self.reply_cost,
        )


def card(
    name: str,
    week: int,
    router: Router,
    score: SystemScore,
    decision: Any,
    train_stats: dict | None,
) -> dict[str, Any]:
    return {
        "model": name,
        "trained_on_weeks": f"1-{week}",
        "sources": router.sources,
        "training_data": train_stats,
        "routing": {
            "temperature": router.temperature,
            "threshold": router.threshold,
            "chosen_on": router.calib.get("slice", "dev"),
            "dev_coverage": router.calib.get("coverage"),
            "dev_routed_accuracy": router.calib.get("routed_accuracy"),
        },
        "weekly_eval": {
            "tickets": score.tickets,
            "system_accuracy": score.accuracy,
            "coverage": score.coverage,
            "cost_per_1000": score.cost_per_1000,
        },
        "gate": {
            "accepted": decision.accepted,
            "against": decision.current,
            "reason": decision.reason,
            "worst_intents": decision.intent_drops[:5],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=DEFAULT_RUN)
    parser.add_argument("--model", default="", help="router kind (default: config router.model)")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "config/run.yaml").read_text())["slow_loop"]
    kind = args.model or cfg.get("router", {}).get("model", "combined")
    weight = float(cfg.get("router", {}).get("mix_weight", 0.5))
    policy = GatePolicy.from_config(cfg)
    run = args.run
    folder = ROOT / "runs" / run / "small_models"
    live, log = LivePointer(folder), GateLog()
    if any(
        r["candidate"].startswith(f"{kind}-week")
        and r["decision"].get("policy", "v1") == policy.name
        for r in log.rows(run)
    ):
        print(
            f"the deploy gate already ran for {run} (live: {live.get()}); see the Small model "
            "tab. Gate decisions are a log: they are not re-run."
        )
        return 0
    if live.get() != NONE and not any(
        r["decision"].get("policy", "v1") == policy.name for r in log.rows(run)
    ):
        live.set(NONE, f"deploy gate re-run from scratch under policy {policy.name}")
    scorer = Scorer(run)
    embedder = Embedder()
    stats = {s["week"]: s["stats"] for s in TrainSetStore().sets(run) if s["variant"] == "full"}
    routers = {
        w: Router.load(ROOT / "runs" / run / "routers" / f"{kind}-week{w}.json")
        for w in range(1, 9)
        if (ROOT / "runs" / run / "routers" / f"{kind}-week{w}.json").exists()
    }
    if not routers:
        print("no routers: run `make router` first", file=sys.stderr)
        return 1

    def current_score() -> SystemScore:
        name = live.get()
        if name == NONE:
            return scorer.score(NONE, None, None)
        live_kind, w = name.rsplit("-week", 1)[0], int(name.rsplit("week", 1)[1])
        r = Router.load(ROOT / "runs" / run / "routers" / f"{live_kind}-week{w}.json")
        return scorer.score(name, r, small_model(live_kind, run, w, embedder, weight))

    haiku_acc = np.mean([h == g for h, g in zip(scorer.haiku, scorer.gold, strict=True)])
    print(
        f"{run}: candidates are the `{kind}` routers; scored on {len(scorer.ids)} weekly-eval "
        f"tickets (Haiku alone {100 * haiku_acc:.1f}%)"
    )
    print(
        f"rule: at least as accurate, no more expensive, no intent with >= "
        f"{policy.min_tickets} tickets down more than {100 * policy.per_intent_max_drop:.0f} "
        "points"
    )
    for w in sorted(routers):
        name = f"{kind}-week{w}"
        cand = scorer.score(name, routers[w], small_model(kind, run, w, embedder, weight))
        cur = current_score()
        d = decide(cand, cur, policy)
        path = folder / "cards" / card_name(name, policy)
        write_card(path, card(name, w, routers[w], cand, d, stats.get(w)))
        log.save(run, w, d, str(path.relative_to(ROOT)))
        if d.accepted:
            live.set(name, f"deploy gate accepted: {d.reason}")
        print(
            f"  week {w}: {name:<16} {'ACCEPTED' if d.accepted else 'refused '} vs {cur.name:<16}"
            f" system {100 * cand.accuracy:5.1f}% (live {100 * cur.accuracy:5.1f}%), "
            f"${cand.cost_per_1000:.3f}/1k, small model takes {100 * cand.coverage:4.1f}%"
        )
        if not d.accepted:
            print(f"           why: {d.reason}")

    # a deliberately weaker real model: the baseline trained on reviewer labels only (once)
    w = 8
    if (folder / "cards" / card_name(f"baseline-reviewer-only-week{w}", policy)).exists():
        print(f"live small model now: {live.get()}")
        return 0
    weak = SmallModel(
        "baseline-reviewer-only",
        embedder=embedder,
        baseline=folder / f"baseline-week{w}-reviewer-only.npz",
    )
    dev = dev_slice()
    p = weak.probs([d["ticket_id"] for d in dev], [d["message"] for d in dev])
    pos = {c: i for i, c in enumerate(weak.classes)}
    t = fit_temperature(p, [pos.get(d["gold_intent"], -1) for d in dev])
    q = apply_temperature(p, t)
    ok = [weak.classes[i] == d["gold_intent"] for i, d in zip(q.argmax(1), dev, strict=True)]
    th = choose_threshold(
        q.max(1),
        ok,
        [d["top_intent"] == d["gold_intent"] for d in dev],
        float(cfg["routed_accuracy_max_gap"]),
    )
    weak_router = Router(
        weak.name, w, t, th.threshold, calib={"slice": "dev", **th.__dict__}, sources=weak.sources
    )
    name = f"{weak.name}-week{w}"
    cand, cur = scorer.score(name, weak_router, weak), current_score()
    d = decide(cand, cur, policy)
    path = folder / "cards" / card_name(name, policy)
    write_card(path, card(name, w, weak_router, cand, d, None))
    log.save(run, w, d, str(path.relative_to(ROOT)))
    if d.accepted:
        live.set(name, f"deploy gate accepted: {d.reason}")
    print(
        f"\ndeliberately weaker: {name} vs live {cur.name}: "
        f"{'ACCEPTED (!)' if d.accepted else 'REFUSED'} - {d.reason}"
    )
    print(f"live small model now: {live.get()}")
    equivalence_check(run, scorer, policy)
    return 0 if not d.accepted else 1


def equivalence_check(run: str, scorer: Scorer, policy: GatePolicy) -> None:
    """Two copies of the same fine-tuned model that differ only by random seed: the per-intent
    check should not call either one's intents collapsed."""
    folder = ROOT / "runs" / run / "small_models" / "mpnet"
    router = Router.load(ROOT / "runs" / run / "routers" / "mpnet-week8.json")
    a = scorer.score("mpnet-week8-seed0", router, SmallModel("mpnet", logits=folder / "week8.npz"))
    b = scorer.score(
        "mpnet-week8-seed1", router, SmallModel("mpnet", logits=folder / "week8_seed1.npz")
    )
    v1 = GatePolicy(policy.per_intent_max_drop, policy.min_tickets)
    flagged = {}
    for pol in (v1, policy):
        d = decide(b, a, pol)
        thr = pol.per_intent_max_drop + 1e-9
        flagged[pol.name] = [
            x["intent"]
            for x in d.intent_drops
            if x["drop"] > thr and (pol.significance is None or x.get("p", 0) < pol.significance)
        ]
    print(
        f"\nequivalence check (same model, seed 1 vs seed 0; {100 * b.accuracy:.1f}% vs "
        f"{100 * a.accuracy:.1f}%): intents flagged as collapsed: v1 {len(flagged['v1'])} "
        f"{flagged['v1']}, {policy.name} {len(flagged[policy.name])} {flagged[policy.name]}"
    )


def card_name(name: str, policy: GatePolicy) -> str:
    return f"{name}.json" if policy.name == "v1" else f"{name}--{policy.name}.json"


if __name__ == "__main__":
    raise SystemExit(main())

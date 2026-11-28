"""Arm B: the fast loop (PLAN.md Core 1), learning between weeks through gated memory versions.

Each week the agent uses the live memory version. After the week, for every `candidate_every`
reviewed tickets:

1. build a candidate: live memory + that chunk's corrections as examples + a rule for every
   intent pair now mixed up `rule_min_confusions`+ times; prune rules that had a full week to
   fire and never did, or keep getting overridden; cap at `max_rules`;
2. gate it (regression on past randomly reviewed, approved tickets + the 200-ticket
   canary);
3. if it's rejected and brought new rules, gate the same candidate without the new rules, so one
   bad rule can't stop the agent learning its examples.

Every decision lands in the run's gate log, tagged with its week.
"""

from __future__ import annotations

import hashlib
from typing import Any

from agent.pipeline import Agent
from agent.predict import MemoryPredictor
from agent.trace import TraceStore
from memory.embed import Embedder
from memory.examples import ExampleIndex, corrections_from_labels
from memory.gate import GatePolicy, GateResult, gate, gate_log
from memory.rules import RuleWriter, find_mixups, merge_rules, prune, rule_id, usage
from memory.store import Memory, MemoryStore
from sim.reviewer import LabelStore


class FastLoopArm:
    name = "fast"

    def __init__(self, setup: Any, run_id: str, cfg: dict[str, Any]):
        fl = cfg["fast_loop"]
        self.run_id = run_id
        self.chunk = int(fl["candidate_every"])
        self.min_confusions = int(fl["rule_min_confusions"])
        self.max_rules = int(fl["max_rules"])
        self.k = int(fl["max_examples"])
        self.policy = GatePolicy.from_config(fl)
        self.store = MemoryStore.for_run(run_id)
        self.embedder = Embedder()
        self.predict = MemoryPredictor(
            setup.agent.classifier, setup.tickets, self.embedder, examples_per_ticket=self.k
        )
        self.writer = RuleWriter(setup.client, setup.agent.policies)
        self.canary = {t: setup.tickets[t].intent for t in setup.splits["canary"]}
        self.messages = {t: setup.tickets[t].text for t in setup.tickets}
        self.labels_seen: list[dict[str, Any]] | None = None
        self._indexes: dict[str, ExampleIndex] = {}

    # --- hooks -------------------------------------------------------------------------------

    def before_week(self, week: Any, agent: Agent) -> None:
        memory = self.store.live()
        agent.memory, agent.index, agent.examples_per_ticket = memory, self._index(memory), self.k

    def after_week(
        self, week: Any, agent: Agent, traces: TraceStore, run_id: str, labels: list[dict]
    ) -> None:
        if any(g.get("week", 0) > week.number for g in gate_log(self.store.dir)):
            return  # resuming a run: this week's learning already happened
        if self.labels_seen is None:  # resuming a run: everything reviewed before this week
            self.labels_seen = [
                lab for lab in LabelStore().labels(run_id) if lab["week"] < week.number
            ]
        rows = [r for w in range(1, week.number + 1) for r in self._week(traces, run_id, w)]
        chunks = [labels[i : i + self.chunk] for i in range(0, len(labels), self.chunk)]
        for i, chunk in enumerate(chunks, 1):
            self.labels_seen += chunk
            self._propose(week.number, chunk, rows, f"week {week.number}, update {i}/{len(chunks)}")

    # --- one candidate -----------------------------------------------------------------------

    def _propose(self, week: int, chunk: list[dict], rows: list[dict], tag: str) -> None:
        live = self.store.live()
        known = {e["ticket_id"] for e in live.examples}
        added = [
            e for e in corrections_from_labels(chunk, self.messages) if e["ticket_id"] not in known
        ]
        examples = list(live.examples) + added

        have = {r["id"] for r in live.rules}
        fresh = [
            m
            for m in find_mixups(self.labels_seen, self.min_confusions)
            if rule_id(m["intents"]) not in have
        ]
        new_rules = [self.writer.write(m, self.messages, week) for m in fresh]
        kept, pruned = self._prune(live, rows, week)
        rules = merge_rules(kept, new_rules, self.max_rules)

        if not added and not new_rules and not pruned:
            return
        note = (
            f"{tag}: +{len(added)} examples"
            + (f", +{len(new_rules)} rules" if new_rules else "")
            + (f", pruned {len(pruned)} rules" if pruned else "")
        )
        cand = self.store.create(examples=examples, rules=rules, parent=live.version, note=note)
        result = self._gate(cand, week, "with new rules" if new_rules else "examples")
        if not result.accepted and new_rules and (added or pruned):
            retry = self.store.create(
                examples=examples,
                rules=kept,
                parent=live.version,
                note=f"{tag}: retry without the new rules",
            )
            self._gate(retry, week, "retry without new rules")

    def _prune(self, live: Memory, rows: list[dict], week: int):
        """Judge each rule only on weeks after it was written, once it has had a full week."""
        old = [r for r in live.rules if r.get("week", week) < week]
        if not old:
            return list(live.rules), []
        stats = {}
        for r in old:
            later = [row for row in rows if row["week"] > r["week"]]
            stats.update(usage([r], later, self.labels_seen or []))
        kept_old, dropped = prune(old, stats)
        young = [r for r in live.rules if r not in old]
        return kept_old + young, dropped

    def _gate(self, cand: Memory, week: int, kind: str) -> GateResult:
        # "Past right answers" come from the random sample only: ordinary tickets. The unsure
        # ones are borderline, and any prompt change flips ~15% of them either way (Day 15).
        ordinary = [lab for lab in self.labels_seen or [] if lab.get("reason") == "random"]
        return gate(
            self.store,
            cand.version,
            context={"week": week, "kind": kind},
            labels=ordinary,
            canary=self.canary,
            predict=self.predict,
            policy=self.policy,
        )

    def _index(self, memory: Memory) -> ExampleIndex:
        if memory.hash not in self._indexes:
            self._indexes[memory.hash] = ExampleIndex(memory.examples, self.embedder)
        return self._indexes[memory.hash]

    @staticmethod
    def _week(traces: TraceStore, run_id: str, w: int) -> list[dict]:
        return [{**r, "week": w} for r in traces.week_rows(run_id, w)]


class BothLoopsArm(FastLoopArm):
    """Arm C: the fast loop as in arm B, plus the slow loop (PLAN.md Core 2).

    After each week (after the fast loop has learned): build that week's training set from this
    run's own labels and traces, retrain the baseline small model (local, seconds), build its
    router (temperature and threshold on the dev tickets Haiku answered), and put it through the
    deploy gate against what is live. Before each week, the live small model (if any) routes the
    agent's tickets: confident ones skip the LLM classifier and get the cheap reply.

    The gate scores systems on the weekly eval sample with Haiku's recorded answers there, and
    the router's threshold is picked against the large model arm C would otherwise use: Haiku with
    the memory that goes live next week, on a fixed sample of dev tickets (slow_loop.router.
    reference: memory). The first arm C run used Haiku's recorded dev answers without memory
    (reference: frozen); the small model cleared that bar by week 6 and took every ticket.
    """

    name = "both"

    def __init__(self, setup: Any, run_id: str, cfg: dict[str, Any]):
        super().__init__(setup, run_id, cfg)
        from pathlib import Path

        from small_model.deploy_gate import GateLog, GatePolicy, LivePointer
        from small_model.run_dataset import DEFAULT_RUN
        from small_model.run_deploy_gate import Scorer
        from small_model.run_router import dev_slice

        root = Path(__file__).resolve().parents[2]
        self.root = root
        self.slow = cfg["slow_loop"]
        self.folder = root / "runs" / run_id / "small_models"
        self.router_dir = root / "runs" / run_id / "routers"
        self.live = LivePointer(self.folder)
        self.gate_log = GateLog()
        self.gate_policy = GatePolicy.from_config(self.slow)
        self.scorer = Scorer(DEFAULT_RUN)  # Haiku's eval answers and the recorded call costs
        self.dev = dev_slice(full=True)
        rc = self.slow.get("router", {})
        self.reference = rc.get("reference", "frozen")
        n = int(rc.get("reference_dev_tickets", 600))
        # a fixed, deterministic sample: the same dev tickets every week
        self.ref_dev = sorted(
            self.dev, key=lambda d: hashlib.sha256(d["ticket_id"].encode()).hexdigest()
        )[:n]

    # --- hooks -------------------------------------------------------------------------------

    def before_week(self, week: Any, agent: Agent) -> None:
        super().before_week(week, agent)
        name = self.live.get()
        if name == "none":
            agent.router = agent.small = None
            return
        agent.router, agent.small = self._load(int(name.rsplit("week", 1)[1]))

    def after_week(
        self, week: Any, agent: Agent, traces: TraceStore, run_id: str, labels: list[dict]
    ) -> None:
        super().after_week(week, agent, traces, run_id, labels)
        if any(r["week"] == week.number for r in self.gate_log.rows(run_id)):
            return  # resuming: this week's slow loop already ran
        self._slow_loop(week.number, traces, run_id)

    # --- the slow loop -----------------------------------------------------------------------

    def _load(self, w: int) -> tuple[Any, Any]:
        from small_model.router import Router, SmallModel

        router = Router.load(self.router_dir / f"baseline-week{w}.json")
        return router, SmallModel(
            "baseline", baseline=self.folder / f"baseline-week{w}.npz", embedder=self.embedder
        )

    def _slow_loop(self, w: int, traces: TraceStore, run_id: str) -> None:
        from small_model.baseline import train
        from small_model.dataset import TrainSetStore, build_week, read
        from small_model.deploy_gate import decide, write_card
        from small_model.router import (
            Router,
            SmallModel,
            apply_temperature,
            choose_threshold,
            fit_temperature,
        )
        from small_model.run_deploy_gate import card

        rows = [{**t, "week": k} for k in range(1, w + 1) for t in traces.week_rows(run_id, k)]
        labels = [lab for lab in LabelStore().labels(run_id) if lab["week"] <= w]
        ts = build_week(
            self.root,
            run_id,
            w,
            rows,
            labels,
            min_conf=float(self.slow["pseudo_label_min_conf"]),
            holdout_rate=float(self.slow["calibration_holdout"]),
            store=TrainSetStore(),
        )
        model_path = self.folder / f"baseline-week{w}.npz"
        if not model_path.exists():
            model, _ = train(
                read(self.root / ts.path), self.embedder, c=float(self.slow["baseline_c"])
            )
            model.save(model_path)
        sm = SmallModel("baseline", baseline=model_path, embedder=self.embedder)

        p = sm.probs([d["ticket_id"] for d in self.dev], [d["message"] for d in self.dev])
        pos = {c: i for i, c in enumerate(sm.classes)}
        gold = [d["gold_intent"] for d in self.dev]
        t = fit_temperature(p, [pos.get(g, -1) for g in gold])  # temperature: all of dev
        if self.reference == "memory":
            # the threshold: the fixed dev sample, against Haiku with next week's memory
            memory = self.store.live()
            ids = [d["ticket_id"] for d in self.ref_dev]
            said = self.predict(memory, ids)
            dev = self.ref_dev
            large_ok = [said[d["ticket_id"]] == d["gold_intent"] for d in dev]
            ref = {"reference": "haiku+memory", "memory_version": memory.version}
            pick = [self.dev.index(d) for d in dev]
            q = apply_temperature(p[pick], t)
        else:
            dev = self.dev
            large_ok = [d["top_intent"] == d["gold_intent"] for d in dev]
            ref = {"reference": "haiku, no memory"}
            q = apply_temperature(p, t)
        ok = [sm.classes[i] == d["gold_intent"] for i, d in zip(q.argmax(axis=1), dev, strict=True)]
        th = choose_threshold(
            q.max(axis=1), ok, large_ok, float(self.slow["routed_accuracy_max_gap"])
        )
        router = Router(
            "baseline",
            w,
            t,
            th.threshold,
            calib={"slice": "dev", **ref, **th.__dict__},
            sources=sm.sources,
        )
        rpath = self.router_dir / f"baseline-week{w}.json"
        if not rpath.exists():
            router.save(rpath)

        name = f"baseline-week{w}"
        cand = self.scorer.score(name, router, sm)
        live = self.live.get()
        if live == "none":
            cur = self.scorer.score("none", None, None)
        else:
            lr, ls = self._load(int(live.rsplit("week", 1)[1]))
            cur = self.scorer.score(live, lr, ls)
        d = decide(cand, cur, self.gate_policy)
        cpath = self.folder / "cards" / f"{name}.json"
        if not cpath.exists():
            write_card(cpath, card(name, w, router, cand, d, ts.stats))
        self.gate_log.save(run_id, w, d, str(cpath.relative_to(self.root)))
        if d.accepted:
            self.live.set(name, f"deploy gate accepted: {d.reason}")
        print(
            f"    slow loop week {w}: {ts.stats['train']} training rows; router takes "
            f"{100 * th.coverage:.0f}% of dev; gate {'ACCEPTED' if d.accepted else 'refused'} "
            f"({100 * cand.accuracy:.1f}% vs live {100 * cur.accuracy:.1f}%); "
            f"live: {self.live.get()}" + ("" if d.accepted else f"; {d.reason[:90]}"),
            flush=True,
        )

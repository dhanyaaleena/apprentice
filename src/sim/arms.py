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

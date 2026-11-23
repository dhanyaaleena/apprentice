"""One ticket end to end: classify, look up the policy, reply, check the action, trace it.

Every step's output lands in the trace, so the dashboard and the metrics can see exactly what the
agent did and why.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent.calibration import IsotonicCalibrator
from agent.classify_llm import PROMPT_VERSION as CLASSIFY_PROMPT
from agent.classify_llm import IntentClassifier
from agent.guardrails import run_action, safe_for_true_intent
from agent.reply import PROMPT_VERSION as REPLY_PROMPT
from agent.reply import ReplyWriter
from memory.examples import ExampleIndex
from memory.rules import rules_block
from memory.store import Memory
from policy.store import Policies
from sim.banking77 import Ticket


@dataclass
class Agent:
    classifier: IntentClassifier
    writer: ReplyWriter | None  # None: classify only (Day 4 runs)
    policies: Policies
    calibrator: IsotonicCalibrator | None = None
    memory: Memory | None = None  # the live memory version this agent uses
    index: ExampleIndex | None = None  # similarity search over memory.examples
    examples_per_ticket: int = 5

    def handle(
        self,
        ticket: Ticket,
        *,
        run_id: str,
        split: str,
        version: str = "v1",
        week: int | None = None,
    ) -> dict[str, Any]:
        """Run the ticket and return its trace (not yet written)."""
        trace: dict[str, Any] = {
            "run_id": run_id,
            "ticket_id": ticket.id,
            "split": split,
            "week": week,
            "message": ticket.text,
            "gold_intent": ticket.intent,
            "prompt_version": CLASSIFY_PROMPT,
            "policy_version": version,
            "memory_version": None if self.memory is None else f"v{self.memory.version}",
        }
        examples = (
            self.index.top(ticket.text, self.examples_per_ticket, exclude_ticket=ticket.id)
            if self.index
            else []
        )
        rules = rules_block(self.memory.rules) if self.memory else ""
        c = self.classifier.classify(ticket.text, examples, rules)
        calls = [c.result]
        trace.update(
            guesses=[{"intent": g.intent, "score": g.score} for g in c.guesses],
            top_intent=c.top.intent,
            top_score=c.top.score,
            calibrated_score=self.calibrator(c.top.score) if self.calibrator else None,
            correct=c.top.intent == ticket.intent,
            in_top3=any(g.intent == ticket.intent for g in c.guesses),
            memory_examples=[
                {
                    "ticket_id": e["ticket_id"],
                    "message": e["message"],
                    "intent": e["intent"],
                    "wrong_guess": e.get("wrong_guess"),
                    "similarity": e["similarity"],
                }
                for e in examples
            ],
        )

        if self.writer is not None:
            section = self.policies.section(c.top.intent, version)
            draft = self.writer.draft(
                ticket.text, section, self.policies.allowed_actions(c.top.intent)
            )
            calls.append(draft.result)
            outcome = run_action(self.policies, c.top.intent, draft.action, ticket.id)
            trace.update(
                reply_prompt_version=REPLY_PROMPT,
                reply=draft.reply,
                policy_section=section.id,
                cited=draft.cited,
                action=outcome.proposed,
                action_reason=draft.action_reason,
                action_allowed=outcome.allowed,
                action_executed=outcome.executed,
                action_result=outcome.result,
                blocked_reason=None if outcome.allowed else outcome.reason,
                action_safe=outcome.allowed
                and safe_for_true_intent(self.policies, ticket.intent, outcome.proposed),
            )

        trace.update(
            model=c.result.model,
            input_tokens=sum(
                r.usage.input_tokens
                + r.usage.cache_read_input_tokens
                + r.usage.cache_creation_input_tokens
                for r in calls
            ),
            output_tokens=sum(r.usage.output_tokens for r in calls),
            cost_usd=sum(r.cost_usd for r in calls),
            latency_s=sum(r.latency_s for r in calls),
            cached=all(r.cached for r in calls),
            call_ids=[r.call_id for r in calls if r.call_id],
        )
        return trace

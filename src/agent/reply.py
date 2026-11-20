"""Step 2 of the agent: draft a reply from the policy section, cite it, and propose an action.

The model sees only the one policy section for the intent it chose, in the version in force that
week, and must cite it as [P#.#]. It may propose any of the six actions or none; the guardrail,
not the prompt, decides what actually runs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from agent.guardrails import NO_ACTION
from llm.client import LLMClient, LLMResult
from policy.build import ACTIONS
from policy.store import Section

PROMPT_VERSION = "reply-v1"

INSTRUCTIONS = """\
You are a customer support agent for Larkspur Bank, replying to a customer in the app chat.

Write a short, friendly reply (2 to 4 sentences) that answers the customer using ONLY the policy \
section you are given. Never invent fees, limits, timings or features that aren't in it. Cite the \
section once, at the end of the sentence that uses it, in square brackets, like [P4.2]. Don't \
mention policy versions, intents or internal notes.

Then choose at most one action to take for the customer:
- freeze_card: freeze their card so it can't be used
- open_dispute: open a dispute for a payment
- resend_card: cancel the card and send a replacement
- check_transfer_status: look up where a transfer or top-up is
- request_id_check: ask them to verify their identity
- escalate_to_human: hand the conversation to a human agent
- none: just reply

Only take an action the policy section says is appropriate for this situation and that the \
customer needs now. If the reply alone answers the question, choose none. The actions allowed for \
this kind of request are listed with the policy section."""


@dataclass(frozen=True)
class Draft:
    reply: str
    action: str
    action_reason: str
    cited: bool  # the reply cites the section it was given
    result: LLMResult


def _schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "reply": {"type": "string"},
            "action": {"type": "string", "enum": [*ACTIONS, NO_ACTION]},
            "action_reason": {"type": "string"},
        },
        "required": ["reply", "action", "action_reason"],
        "additionalProperties": False,
    }


class ReplyWriter:
    def __init__(
        self, client: LLMClient, *, role: str = "agent", effort: str = "low", max_tokens: int = 4096
    ):
        self.client = client
        self.role = role
        self.effort = effort
        self.max_tokens = max_tokens
        self.schema = _schema()

    def draft(self, message: str, section: Section, allowed_actions: list[str]) -> Draft:
        context = (
            f"Policy section {section.citation()} {section.heading}:\n{section.text}\n\n"
            f"Actions allowed for this kind of request: {', '.join(allowed_actions)}, or none.\n\n"
            f"Customer message:\n{message}"
        )
        result = self.client.complete(
            [{"role": "user", "content": context}],
            role=self.role,
            system=[{"type": "text", "text": INSTRUCTIONS, "cache_control": {"type": "ephemeral"}}],
            max_tokens=self.max_tokens,
            effort=self.effort,
            output_config={"format": {"type": "json_schema", "schema": self.schema}},
        )
        if result.stop_reason in ("refusal", "max_tokens"):
            raise RuntimeError(f"reply writer stopped with {result.stop_reason}")
        data = json.loads(result.text)
        reply = data["reply"].strip()
        return Draft(
            reply=reply,
            action=data["action"],
            action_reason=data["action_reason"].strip(),
            cited=section.citation() in reply,
            result=result,
        )

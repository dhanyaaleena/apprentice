"""Answer judge, sampling, agreement and the hand-grading flow. Fake model: no API calls."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from eval.judge import (
    GradeStore,
    Judge,
    agreement,
    cites_correct_section,
    cohen_kappa,
    sample_for_judging,
)
from llm.client import LLMClient, ResponseCache
from llm.config import ModelPrice, ModelsConfig
from policy.store import Policies

REPO = Path(__file__).resolve().parents[1]
POLICIES = Policies.load(REPO)


def test_kappa():
    assert cohen_kappa(["pass", "fail", "pass"], ["pass", "fail", "pass"]) == 1.0
    assert cohen_kappa([], []) is None
    # always agreeing on the only label used is perfect, not undefined
    assert cohen_kappa(["pass", "pass"], ["pass", "pass"]) == 1.0
    k = cohen_kappa(["pass", "pass", "fail", "fail"], ["pass", "fail", "pass", "fail"])
    assert k == pytest.approx(0.0)


def test_sample_is_fixed_per_week_and_skips_unreplied():
    rows = [
        {"ticket_id": f"t{i}", "week": 1 + i % 2, "reply": "r" if i % 5 else None, "error": None}
        for i in range(40)
    ]
    a, b = sample_for_judging(rows, per_week=5), sample_for_judging(rows, per_week=5)
    assert [r["ticket_id"] for r in a] == [r["ticket_id"] for r in b]
    assert len(a) == 10 and all(r["reply"] for r in a)
    assert {r["week"] for r in a} == {1, 2}


def test_citation_check_uses_the_true_intent():
    sec = POLICIES.section("card_arrival", "v1").citation()
    assert cites_correct_section(POLICIES, "card_arrival", f"It's on its way {sec}.")
    assert not cites_correct_section(POLICIES, "age_limit", f"It's on its way {sec}.")


class FakeSDK:
    def __init__(self, answer: dict):
        self.answer, self.requests = answer, []
        self.messages = SimpleNamespace(create=self.create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **params: Any) -> Any:
        self.requests.append(params)
        data = {
            "model": params["model"],
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": json.dumps(self.answer)}],
            "usage": {"input_tokens": 900, "output_tokens": 120},
        }
        return SimpleNamespace(to_dict=lambda: data)


def test_judge_sees_the_policy_version_in_force(tmp_path: Path):
    answer = {
        "answers_question": True,
        "follows_policy": False,
        "uses_outdated_policy": True,
        "verdict": "fail",
        "reason": "Quotes the old £200 free ATM limit.",
    }
    config = ModelsConfig(
        roles={"agent": "a", "judge": "j"},
        models={"a": ModelPrice(1, 1, 1, 0.1), "j": ModelPrice(4, 20, 5, 0.2)},
        cache_dir=tmp_path / "cache",
    )
    client = LLMClient(config, sdk=FakeSDK(answer), cache=ResponseCache(config.cache_dir))
    grade, result = Judge(client, POLICIES).grade(
        "how much can I take out free?", "cash_withdrawal_charge", "v2", "Free up to £200 [P12.2]."
    )
    assert grade.verdict == "fail" and grade.uses_outdated_policy
    sent = client.sdk.requests[0]
    content = sent["messages"][0]["content"]
    assert POLICIES.section("cash_withdrawal_charge", "v2").text in content  # v2, not v1
    assert "£100" in content and sent["model"] == "j"


def save(store: GradeStore, ticket: str, grader: str, verdict: str, week: int = 1) -> None:
    store.save(
        {
            "run_id": "r",
            "ticket_id": ticket,
            "week": week,
            "policy_version": "v1",
            "grader": grader,
            "verdict": verdict,
            "reason": f"{grader} says {verdict}",
        }
    )


def test_agreement_only_counts_tickets_both_graded(tmp_path: Path):
    store = GradeStore(tmp_path / "calls.db")
    for t, v in [("a", "pass"), ("b", "fail"), ("c", "pass"), ("d", "pass")]:
        save(store, t, "judge", v)
    save(store, "a", "human", "pass")
    save(store, "b", "human", "pass")
    a = agreement(store)
    assert a["pairs"] == 2 and a["agreement"] == 0.5
    assert a["disagreements"][0]["ticket_id"] == "b"


def test_grading_flow_hides_the_judge_until_you_decide(tmp_path: Path):
    from agent.trace import TraceStore
    from ui import grade_api

    (tmp_path / "data").symlink_to(REPO / "data")  # policies for the panel
    traces, store = TraceStore(tmp_path / "runs/calls.db"), GradeStore(tmp_path / "runs/calls.db")
    for i, week in enumerate([1, 1, 6]):
        tid = f"t{i}"
        traces.write(
            {
                "run_id": "r",
                "ticket_id": tid,
                "split": "stream",
                "week": week,
                "message": "msg",
                "gold_intent": "card_arrival",
                "guesses": [],
                "top_intent": "card_arrival",
                "top_score": 0.9,
                "correct": True,
                "in_top3": True,
                "reply": "reply",
                "policy_section": "P1.5",
                "policy_version": "v2" if week >= 6 else "v1",
            }
        )
        save(store, tid, "judge", "pass", week)

    status, s = grade_api.grading_state(tmp_path)
    assert status == 200 and s["total"] == 3 and s["done"] == 0
    item = s["next"]
    assert "verdict" not in item and item["section"]["id"] == "P1.5"
    assert item["week"] == 1 and s["agreement"]["pairs"] == 0

    answers = {"answers_question": True, "follows_policy": False, "uses_outdated_policy": False}
    status, r = grade_api.submit_grade(
        tmp_path, {"run_id": "r", "ticket_id": item["ticket_id"], **answers}
    )
    assert status == 200 and r["mine"]["verdict"] == "fail"  # derived: follows_policy is No
    assert r["judge"]["verdict"] == "pass" and r["agree"] is False
    _, s = grade_api.grading_state(tmp_path)
    assert s["done"] == 1 and s["next"]["week"] == 6  # spread across weeks
    assert s["history"][0]["mine"] == "fail" and s["history"][0]["agree"] is False

    # reopen and change the grade
    _, again = grade_api.grading_state(tmp_path, "r", item["ticket_id"])
    assert (
        again["next"]["mine"]["follows_policy"] == 0 and again["next"]["judge"]["verdict"] == "pass"
    )
    status, r = grade_api.submit_grade(
        tmp_path, {"run_id": "r", "ticket_id": item["ticket_id"], **answers, "follows_policy": True}
    )
    assert r["mine"]["verdict"] == "pass" and r["agree"] is True
    _, s = grade_api.grading_state(tmp_path)
    assert s["done"] == 1 and s["agreement"]["pairs"] == 1 and s["agreement"]["agreement"] == 1.0

    assert grade_api.grading_state(tmp_path, "r", "nope")[0] == 404
    assert grade_api.submit_grade(tmp_path, {"run_id": "r", "ticket_id": "t9", **answers})[0] == 404
    assert grade_api.submit_grade(tmp_path, {"run_id": "r", "ticket_id": "t1"})[0] == 400


def test_judged_per_week_scales_with_week_size_not_run_size():
    from eval.run_judge import judged_per_week

    rows = [{"week": w} for w in range(1, 9) for _ in range(100)]  # 8 weeks x 100 tickets
    assert judged_per_week(rows, per_1000=100, tickets_per_week=1000) == 10
    full_weeks = [{"week": w} for w in range(1, 9) for _ in range(1000)]
    assert judged_per_week(full_weeks, per_1000=100, tickets_per_week=1000) == 100
    with pytest.raises(ValueError, match="no week"):
        judged_per_week([{"ticket_id": "t"}] * 800, per_1000=100, tickets_per_week=1000)

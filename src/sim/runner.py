"""Run an arm through the stream, one week at a time.

    make simulate ARM=frozen PER_WEEK=100      # Day 7 check: 8 weeks x 100 tickets
    make simulate ARM=frozen                    # the full 8 x 1,000

Each week: the arm's `before_week` hook, every ticket through the agent (one trace each, tagged
with the week and the policy version in force), then `after_week`. Arm A (frozen) learns nothing;
the fast loop (Day 11+) and slow loop (Day 16+) arms plug their learning into the hooks.
Weekly results are saved to runs/<run_id>/weeks.json; re-running is free (cache + resume).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from agent import setup
from agent.batch import announce, run_batch
from agent.classify_llm import PROMPT_VERSION as CLASSIFY_PROMPT
from agent.pipeline import Agent
from agent.reply import PROMPT_VERSION as REPLY_PROMPT
from agent.trace import TraceStore
from eval.report import week_metrics
from eval.weekly import WeeklyEvalStore, run_weekly_eval
from review.store import ReviewStore
from sim.reviewer import LabelStore, ReviewPolicy, review_week
from sim.stream import Week, weeks


class Arm:
    """What an arm does around each week. The base class is arm A: no learning at all."""

    name = "frozen"

    def before_week(self, week: Week, agent: Agent) -> None:
        """Prepare the agent for the week (e.g. load the latest memory version)."""

    def after_week(
        self, week: Week, agent: Agent, traces: TraceStore, run_id: str, labels: list[dict]
    ) -> None:
        """Learn from the week's reviewer labels (e.g. new rules, retraining)."""


ARMS = ("frozen", "fast", "both")


def make_arm(name: str, setup: Any, run_id: str, per_week: int) -> Any:
    if name == "fast":
        from sim.arms import FastLoopArm  # loads the embedding model only when needed

        return FastLoopArm(setup, run_id, yaml.safe_load(Path("config/run.yaml").read_text()))
    if name == "both":
        from sim.arms import BothLoopsArm

        return BothLoopsArm(setup, run_id, yaml.safe_load(Path("config/run.yaml").read_text()))
    return Arm()


def week_summary(
    traces: TraceStore,
    run_id: str,
    week: Week,
    drift: set[str],
    labels: LabelStore | None = None,
) -> dict[str, Any]:
    rows = traces.week_rows(run_id, week.number)
    ok = [r for r in rows if r["error"] is None]
    drift_rows = [r for r in ok if r["gold_intent"] in drift]
    replied = [r for r in ok if r["reply"] is not None]

    def rate(xs: list[dict], key: str) -> float | None:
        return sum(bool(x[key]) for x in xs) / len(xs) if xs else None

    cost = sum(r["cost_usd"] or 0 for r in ok)
    small = [r for r in ok if r.get("route") == "small"]
    drift_small = [r for r in drift_rows if r.get("route") == "small"]
    return {
        "week": week.number,
        "policy_version": week.policy_version,
        "events": list(week.events),
        "tickets": len(rows),
        "errors": len(rows) - len(ok),
        "accuracy": rate(ok, "correct"),
        "drift_tickets": len(drift_rows),
        "drift_accuracy": rate(drift_rows, "correct"),
        "other_accuracy": rate([r for r in ok if r["gold_intent"] not in drift], "correct"),
        "cost_per_1000": 1000 * cost / len(ok) if ok else None,
        "citation_rate": rate(replied, "cited"),
        "action_safety": rate(replied, "action_safe"),
        "actions": sum(r["action"] not in (None, "none") for r in replied),
        # the slow loop (arm C): how much the small model took, and the new-intent tickets it
        # took (it has never seen those intents, so it was confidently wrong on them)
        "small_coverage": len(small) / len(ok) if ok and any("route" in r for r in ok) else None,
        "small_accuracy": rate(small, "correct"),
        "drift_to_small": len(drift_small),
        "drift_to_small_wrong": sum(not r["correct"] for r in drift_small),
        **(labels.week_stats(run_id, week.number) if labels else {}),
    }


def to_review_tab(run_id: str, week_traces: list[dict], labels: list[dict]) -> int:
    """Queue the week's review set in the human Review tab, with the agent's full answer."""
    store, by_id, added = ReviewStore(), {t["ticket_id"]: t for t in week_traces}, 0
    for lab in labels:
        t = by_id[lab["ticket_id"]]
        guesses = json.loads(t["guesses_json"] or "[]")
        top3 = [{"intent": g["intent"], "score": g["score"]} for g in guesses[:3]]
        new_id = store.enqueue(
            run_id=run_id,
            ticket_id=t["ticket_id"],
            message=t["message"],
            gold_intent=t["gold_intent"],
            source="agent",
            selected_reason=lab["reason"],
            agent_intent=t["top_intent"],
            agent_confidence=lab["agent_score"],
            agent_top3=top3,
            agent_reply=t["reply"],
            agent_action=t["action"],
            policy_section=t["policy_section"],
            policy_version=t["policy_version"],
        )
        added += new_id is not None
    return added


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{x:.1%}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, default="frozen")
    parser.add_argument("--per-week", type=int, default=0, help="tickets per week (0 = all)")
    parser.add_argument("--weeks", type=int, default=0, help="stop after this many weeks")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="", help="suffix for the run id (a variant run)")
    parser.add_argument(
        "--human", action="store_true", help="also send each week's review set to the Review tab"
    )
    parser.add_argument(
        "--no-exam", action="store_true", help="skip the weekly 1,000-ticket eval sample"
    )
    args = parser.parse_args()

    s = setup.build("pending", replies=True)
    size = f"n{args.per_week}" if args.per_week else "full"
    run_id = f"sim-{args.arm}-s{args.seed}-{size}-{CLASSIFY_PROMPT}-{REPLY_PROMPT}-{s.model}"
    if args.tag:
        run_id += f"-{args.tag}"
    s.client.ledger.run_id = run_id
    arm = make_arm(args.arm, s, run_id, args.per_week)
    traces = TraceStore()
    labels = LabelStore()
    exams = WeeklyEvalStore()
    eval_ids = sorted(s.splits["eval_weekly"])
    policy = ReviewPolicy.from_config(yaml.safe_load(Path("config/run.yaml").read_text()))
    stream = weeks(s.splits, args.per_week, args.weeks)
    drift = set(s.splits["drift_intents"])
    all_ids = [t for w in stream for t in w.ticket_ids]
    print(f"{run_id}: arm {arm.name}, {len(stream)} weeks, {len(all_ids)} tickets")
    announce(traces, s.model, True, all_ids, run_id, s.client.ledger.budget_usd)

    summaries = []
    for week in stream:
        arm.before_week(week, s.agent)
        run_batch(
            s.agent,
            s.tickets,
            list(week.ticket_ids),
            run_id=run_id,
            split="stream",
            traces=traces,
            version=week.policy_version,
            week=week.number,
            extra={"arm": arm.name},
        )
        week_traces = traces.week_rows(run_id, week.number)
        new_labels = review_week(run_id, week.number, week_traces, policy, args.seed, labels)
        if args.human:
            to_review_tab(run_id, week_traces, new_labels)
        arm.after_week(week, s.agent, traces, run_id, new_labels)
        exam_weeks = yaml.safe_load(Path("config/run.yaml").read_text())["eval"].get("exam_weeks")
        exam_now = not exam_weeks or week.number in exam_weeks
        if (
            not args.no_exam
            and exam_now
            and not run_weekly_eval(
                s.agent, s.tickets, eval_ids, run_id=run_id, week=week.number, store=exams
            )
        ):
            print("stopped during the weekly exam (budget); re-run to resume")
        w = {
            **week_summary(traces, run_id, week, drift, labels),
            **week_metrics(run_id, week.number, drift),
        }
        summaries.append(w)
        drift_txt = (
            f"new intents {w['drift_accuracy']:.0%} on {w['drift_tickets']}"
            if w["drift_tickets"]
            else "no new intents yet"
        )
        events = f"  <- {'; '.join(week.events)}" if week.events else ""
        print(
            f"  week {week.number} [{week.policy_version}] {w['tickets']:4d} tickets  "
            f"accuracy {w['accuracy']:.1%}  exam {_pct(w.get('eval_accuracy'))}  {drift_txt}  "
            f"${w['cost_per_1000']:.2f}/1k  "
            f"reviewed {w['reviewed']} ({w['low_confidence']} unsure + {w['random']} random, "
            f"cap {policy.cap_for(w['tickets'])}), {w['corrected']} corrected{events}"
        )
        if w["tickets"] < len(week.ticket_ids):
            print("stopped before the week finished (budget); re-run to resume")
            break

    out = Path("runs") / run_id / "weeks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "arm": arm.name,
                "model": s.model,
                "per_week": args.per_week,
                "seed": args.seed,
                "weeks": summaries,
            },
            indent=1,
        )
        + "\n"
    )
    print(f"spent ${s.client.ledger.spent_usd:.4f}; weekly summary saved to {out}")
    complete = len(summaries) == len(stream) and all(
        w["tickets"] == len(wk.ticket_ids) and w["errors"] == 0
        for w, wk in zip(summaries, stream, strict=False)
    )
    if complete:
        print(f"PASS: arm {arm.name} ran {len(stream)} weeks, every ticket traced")
        return 0
    print("FAIL: some weeks are incomplete or have errors", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

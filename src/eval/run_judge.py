"""Grade a simulation run's sampled replies with the judge; report judge vs human agreement.

    make judge                     # the newest frozen simulation run
    make judge RUN=sim-frozen-...  # a specific run
    make judge-agreement           # after you grade replies in the Review tab

The judge samples 100 replies per 1,000-ticket week (scaled for subsets). The first 50 judged
replies also go to the Review tab's "Grade replies" queue for you to hand-check.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from agent.setup import run_budget
from agent.trace import TraceStore
from eval.judge import (
    GradeStore,
    Judge,
    agreement,
    cites_correct_section,
    sample_for_judging,
)
from llm.client import BudgetExceeded, LLMClient
from policy.store import Policies

HAND_CHECK = 50


def judged_per_week(rows: list[dict], per_1000: int, tickets_per_week: int) -> int:
    """Replies to judge per week: `per_1000` per 1,000-ticket week, scaled to the run's weeks."""
    sizes = Counter(r["week"] for r in rows if r.get("week") is not None)
    if not sizes:
        raise ValueError("rows carry no week; pass trace details, not page rows")
    return max(1, round(per_1000 * max(sizes.values()) / tickets_per_week))


def newest_sim_run(traces: TraceStore) -> str | None:
    runs = [r for r in traces.runs() if r["run_id"].startswith("sim-") and r["replies"]]
    return runs[0]["run_id"] if runs else None


def judge_run(run_id: str) -> int:
    cfg = yaml.safe_load(Path("config/run.yaml").read_text())
    per_1000 = cfg["judge"]["replies_per_week"]
    per_week_tickets = cfg["stream"]["tickets_per_week"]
    traces, grades, policies = TraceStore(), GradeStore(), Policies.load()
    rows = traces.page(run_id, limit=100_000)["rows"]
    if not rows:
        print(f"no traces for {run_id}", file=sys.stderr)
        return 1
    full = [traces.detail(r["id"]) for r in rows]  # details carry the week; page rows don't
    per_week = judged_per_week(full, per_1000, per_week_tickets)
    sample = sample_for_judging(full, per_week)
    todo = [r for r in sample if r["ticket_id"] not in grades.graded_ids(run_id, "judge")]

    client = LLMClient.from_config(run_id=f"judge-{run_id}", budget_usd=run_budget())
    judge = Judge(client, policies)
    model = client.config.model_for("judge")
    mean = traces.mean_cost(model, replies=False)
    print(
        f"judging {len(sample)} replies ({per_week} per week) from {run_id} with {model}; "
        f"{len(todo)} new; budget ${client.ledger.budget_usd:.2f}"
        + ("" if mean is None else f"; about ${mean * len(todo):.2f}")
    )

    def one(r: dict) -> None:
        grade, result = judge.grade(r["message"], r["gold_intent"], r["policy_version"], r["reply"])
        grades.save(
            {
                "run_id": run_id,
                "ticket_id": r["ticket_id"],
                "week": r["week"],
                "policy_version": r["policy_version"],
                "grader": "judge",
                "verdict": grade.verdict,
                "answers_question": grade.answers_question,
                "follows_policy": grade.follows_policy,
                "uses_outdated_policy": grade.uses_outdated_policy,
                "cites_correct_section": cites_correct_section(
                    policies, r["gold_intent"], r["reply"]
                ),
                "reason": grade.reason,
                "model": result.model,
                "cost_usd": result.cost_usd,
                "call_id": result.call_id,
            }
        )

    stopped = False
    if todo:
        try:
            one(todo[0])  # warm the cached instructions first
        except BudgetExceeded:
            stopped = True
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [] if stopped else [pool.submit(one, r) for r in todo[1:]]
        for f in as_completed(futures):
            try:
                f.result()
            except BudgetExceeded:
                stopped = True
    if stopped:
        print("STOPPED: budget reached; re-run with a higher BUDGET to finish")

    judged = grades.grades(run_id, "judge")
    print(
        f"\n{'week':>4} {'policy':>6} {'graded':>6} {'pass':>6} {'off-topic':>9} "
        f"{'off-policy':>10} {'outdated':>8} {'cites right':>11}"
    )
    for w in sorted({g["week"] for g in judged}):
        gs = [g for g in judged if g["week"] == w]
        n = len(gs)

        def share(key: str, value: int = 1, items: list = gs, total: int = n) -> str:
            return f"{sum(g[key] == value for g in items) / total:.0%}"

        print(
            f"{w:>4} {gs[0]['policy_version']:>6} {n:>6} "
            f"{sum(g['verdict'] == 'pass' for g in gs) / n:>6.0%} "
            f"{share('answers_question', 0):>9} {share('follows_policy', 0):>10} "
            f"{share('uses_outdated_policy'):>8} {share('cites_correct_section'):>11}"
        )
    passed = sum(g["verdict"] == "pass" for g in judged)
    print(
        f"overall: {passed}/{len(judged)} pass ({passed / len(judged):.0%}); "
        f"spent ${client.ledger.spent_usd:.4f}"
    )
    print(
        f"hand-check: grade {HAND_CHECK} of these in the dashboard (Review -> Grade replies), "
        f"then run `make judge-agreement`"
    )
    return 0


def report_agreement() -> int:
    a = agreement(GradeStore())
    print(f"judge vs your grades on {a['pairs']} replies")
    if not a["pairs"]:
        print("no hand grades yet: open the dashboard, Review -> Grade replies")
        return 1
    print(
        f"  agreement {a['agreement']:.0%}   Cohen's kappa {a['kappa']:.2f}   "
        f"pass rate: judge {a['judge_pass_rate']:.0%}, you {a['human_pass_rate']:.0%}"
    )
    for d in a["disagreements"][:10]:
        print(
            f"  {d['ticket_id']}: judge {d['judge']} ({d['judge_reason']}) | you {d['human']}"
            + (f" ({d['human_reason']})" if d["human_reason"] else "")
        )
    if a["pairs"] >= HAND_CHECK:
        print(f"PASS: judge agreement with your labels reported on {a['pairs']} replies")
        return 0
    print(f"{HAND_CHECK - a['pairs']} more hand grades needed for the agreement check")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="")
    parser.add_argument("--agreement", action="store_true")
    args = parser.parse_args()
    if args.agreement:
        return report_agreement()
    run_id = args.run or newest_sim_run(TraceStore())
    if not run_id:
        print("no simulation run yet: make simulate ARM=frozen PER_WEEK=100", file=sys.stderr)
        return 1
    return judge_run(run_id)


if __name__ == "__main__":
    raise SystemExit(main())

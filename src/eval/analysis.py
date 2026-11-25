"""Day 24: every number for the write-up, with bootstrap CIs, in one committed summary; charts
drawn only from that summary.

    make analysis

Reads the full-size arm runs (traces, weekly exam), the fine-tuning study (small_models table and
saved logits) and the committed result files; writes docs/results/summary.json and SVG charts in
docs/results/charts/. Bootstrap: 2,000 resamples of tickets (paired: the same resampled tickets
for both sides of a difference), seed from config/run.yaml.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from llm.store import DEFAULT_DB

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "results"
RUN = "sim-{}-s0-full-classify-v1-reply-v1-claude-haiku-5-5"
ARMS = {"A": "frozen", "B": "fast", "C": "both"}
B_RESAMPLES = 2000


def ci(values: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    """Mean and 95% bootstrap interval of a per-ticket 0/1 (or cost) array."""
    idx = rng.integers(0, len(values), size=(B_RESAMPLES, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(values))}


def paired_ci(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    """b - a on the same tickets, resampling tickets jointly."""
    idx = rng.integers(0, len(a), size=(B_RESAMPLES, len(a)))
    diffs = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(b.mean() - a.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(a))}


def arms(rng: np.random.Generator) -> dict[str, Any]:
    drift = set(json.loads((ROOT / "data/splits/splits.json").read_text())["drift_intents"])
    data: dict[str, dict] = {}
    with sqlite3.connect(DEFAULT_DB) as db:
        for arm, name in ARMS.items():
            rows = db.execute(
                "SELECT ticket_id, week, correct, cost_usd, gold_intent, route FROM traces "
                "WHERE run_id = ? AND split = 'stream' AND error IS NULL",
                (RUN.format(name),),
            ).fetchall()
            exam = db.execute(
                "SELECT week, ticket_id, correct FROM weekly_eval WHERE run_id = ? AND error IS "
                "NULL",
                (RUN.format(name),),
            ).fetchall()
            data[arm] = {"stream": {r[0]: r for r in rows}, "exam": exam}
    ids = sorted(set.intersection(*(set(d["stream"]) for d in data.values())))
    late = [t for t in ids if data["A"]["stream"][t][1] >= 3]
    tail = [t for t in ids if data["A"]["stream"][t][1] >= 6]
    new = [t for t in ids if data["A"]["stream"][t][1] >= 5 and data["A"]["stream"][t][4] in drift]
    vec = {a: np.array([data[a]["stream"][t][2] for t in late], float) for a in ARMS}
    cost = {a: 1000 * np.array([data[a]["stream"][t][3] or 0 for t in tail], float) for a in ARMS}
    newv = {a: np.array([data[a]["stream"][t][2] for t in new], float) for a in ARMS}
    weekly = []
    for w in range(1, 9):
        row: dict[str, Any] = {"week": w}
        for a in ARMS:
            ts = [r for r in data[a]["stream"].values() if r[1] == w]
            ex = [r[2] for r in data[a]["exam"] if r[0] == w]
            row[a] = {
                "accuracy": float(np.mean([r[2] for r in ts])),
                "cost_per_1000": float(1000 * np.mean([r[3] or 0 for r in ts])),
                "exam": float(np.mean(ex)) if ex else None,
                "small_share": float(np.mean([r[5] == "small" for r in ts])),
            }
        weekly.append(row)
    exam8 = {}
    for a in ARMS:
        e = {r[1]: r[2] for r in data[a]["exam"] if r[0] == 8}
        exam8[a] = e
    eids = sorted(set.intersection(*(set(e) for e in exam8.values())))
    ev = {a: np.array([exam8[a][t] for t in eids], float) for a in ARMS}
    return {
        "runs": {a: RUN.format(n) for a, n in ARMS.items()},
        "weekly": weekly,
        "weeks_3_8": {
            "accuracy": {a: ci(v, rng) for a, v in vec.items()},
            "B_minus_A": paired_ci(vec["A"], vec["B"], rng),
            "C_minus_A": paired_ci(vec["A"], vec["C"], rng),
            "C_minus_B": paired_ci(vec["B"], vec["C"], rng),
        },
        "weeks_6_8_cost_per_1000": {a: ci(v, rng) for a, v in cost.items()},
        "new_intents_weeks_5_8": {
            "accuracy": {a: ci(v, rng) for a, v in newv.items()},
            "C_minus_B": paired_ci(newv["B"], newv["C"], rng),
        },
        "exam_week_8": {
            "accuracy": {a: ci(v, rng) for a, v in ev.items()},
            "C_minus_B": paired_ci(ev["B"], ev["C"], rng),
        },
    }


def finetuning(rng: np.random.Generator) -> dict[str, Any]:
    from small_model.registry import ModelRegistry

    reg = ModelRegistry()
    src = "sim-frozen-s0-full-classify-v1-reply-v1-claude-haiku-5-5"
    curve = sorted(
        (
            (m["week"], m["kind"], m["metrics"]["accuracy"])
            for m in reg.models("study-learning_curve")
        ),
        key=lambda x: (x[1], x[0]),
    )
    weekly = {}
    for m in reg.models(src):
        if m["variant"] in ("full", "mpnet") and m["kind"] in ("baseline", "finetune"):
            key = (
                "baseline"
                if m["kind"] == "baseline"
                else ("mpnet" if m["variant"] == "mpnet" else "modernbert_day18")
            )
            weekly.setdefault(key, {})[m["week"]] = m["metrics"]["accuracy"]
    seeds = [
        m["metrics"]["accuracy"]
        for m in reg.models(src)
        if m["week"] == 8 and m["variant"].startswith("mpnet")
    ]
    # week 8, paired on the weekly-eval tickets: mpnet (seed 0) vs the baseline
    from memory.embed import Embedder
    from sim.banking77 import load_all
    from small_model.baseline import LinearModel
    from small_model.router import softmax

    splits = json.loads((ROOT / "data/splits/splits.json").read_text())
    tickets = load_all()
    ev = sorted(splits["eval_weekly"])
    gold = np.array([tickets[t].intent for t in ev])
    folder = ROOT / "runs" / src / "small_models"
    base = LinearModel.load(folder / "baseline-week8.npz")
    bpred = np.array(base.predict(Embedder().encode([tickets[t].text for t in ev]))[0])
    z = np.load(folder / "mpnet" / "week8.npz", allow_pickle=False)
    pos = {t: i for i, t in enumerate(z["ticket_ids"].tolist())}
    cls = np.array([str(c) for c in z["classes"]])
    mpred = cls[softmax(z["logits"][[pos[t] for t in ev]].astype(np.float32)).argmax(1)]
    return {
        "learning_curve_dev": [{"size": s, "model": k, "accuracy": a} for s, k, a in curve],
        "weekly_eval": weekly,
        "week8_mpnet_seeds": seeds,
        "week8_mpnet_minus_baseline": paired_ci(
            (bpred == gold).astype(float), (mpred == gold).astype(float), rng
        ),
        "haiku_eval": 0.863,
    }


# --- charts (static SVG; colours from the validated reference palette) ---------------------

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e8e7e3"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def line_chart(
    path: Path,
    title: str,
    subtitle: str,
    xs: list,
    series: list[dict],
    y_label: str,
    y_min: float,
    y_max: float,
    x_label: str = "Week",
    refs: list[dict] | None = None,
    log_x: bool = False,
    pct: bool = True,
) -> None:
    W, H, L, R, T, B = 760, 380, 56, 150, 70, 50
    import math

    xv = [math.log(x) for x in xs] if log_x else list(xs)

    def x(v: float) -> float:
        return L + (((math.log(v) if log_x else v) - xv[0]) / ((xv[-1] - xv[0]) or 1)) * (W - L - R)

    y = lambda v: T + (1 - (v - y_min) / (y_max - y_min)) * (H - T - B)  # noqa: E731
    fmt = (lambda v: f"{100 * v:.0f}%") if pct else (lambda v: f"${v:.2f}")
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
        f'height="{H}" font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
        f'<text x="{L}" y="26" font-size="16" font-weight="600" fill="{INK}">{title}</text>',
        f'<text x="{L}" y="46" font-size="12" fill="{INK2}">{subtitle}</text>',
    ]
    for i in range(5):
        v = y_min + i * (y_max - y_min) / 4
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}"/>')
        out.append(
            f'<text x="{L - 8}" y="{y(v) + 4:.1f}" text-anchor="end" font-size="11" '
            f'fill="{INK2}">{fmt(v)}</text>'
        )
    for v in xs:
        lab = f"{v:,}" if isinstance(v, int) and v >= 1000 else str(v)
        out.append(
            f'<text x="{x(v):.1f}" y="{H - B + 18}" text-anchor="middle" font-size="11" '
            f'fill="{INK2}">{lab}</text>'
        )
    out.append(
        f'<text x="{(L + W - R) / 2:.0f}" y="{H - 10}" text-anchor="middle" '
        f'font-size="11" fill="{INK2}">{x_label}</text>'
    )
    out.append(
        f'<text x="14" y="{(T + H - B) / 2:.0f}" font-size="11" fill="{INK2}" '
        f'transform="rotate(-90 14 {(T + H - B) / 2:.0f})" text-anchor="middle">'
        f"{y_label}</text>"
    )
    labels = []
    for ref in refs or []:
        out.append(
            f'<line x1="{L}" x2="{W - R}" y1="{y(ref["value"]):.1f}" '
            f'y2="{y(ref["value"]):.1f}" stroke="{INK2}" stroke-dasharray="4 4"/>'
        )
        out.append(
            f'<text x="{L + 6}" y="{y(ref["value"]) - 6:.1f}" font-size="11" '
            f'fill="{INK2}">{ref["label"]}</text>'
        )
    for s in series:
        pts = [(x(a), y(b)) for a, b in s["points"] if b is not None]
        if not pts:
            continue
        out.append(
            f'<polyline fill="none" stroke="{s["color"]}" stroke-width="2" points="'
            + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
            + '"/>'
        )
        for a, b in pts:
            out.append(
                f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{s["color"]}" '
                f'stroke="{SURFACE}" stroke-width="2"/>'
            )
        labels.append((pts[-1][1] + 4, s["label"], INK))
    labels.sort()
    placed: list[float] = []
    for ly, text, col in labels:
        while any(abs(ly - p) < 14 for p in placed):
            ly += 14
        placed.append(ly)
        dot = next((s["color"] for s in series if s["label"] == text), None)
        if dot:
            out.append(
                f'<rect x="{W - R + 8}" y="{ly - 8}" width="8" height="8" rx="2" fill="{dot}"/>'
            )
        out.append(
            f'<text x="{W - R + (20 if dot else 8)}" y="{ly:.1f}" font-size="12" '
            f'fill="{col}">{text}</text>'
        )
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n")


def charts(summary: dict[str, Any]) -> list[str]:
    d = OUT / "charts"
    d.mkdir(parents=True, exist_ok=True)
    weeks = list(range(1, 9))
    wk = summary["arms"]["weekly"]
    names = {"A": "A: frozen", "B": "B: fast loop", "C": "C: both loops"}
    made = []
    line_chart(
        d / "arms-accuracy.svg",
        "Stream accuracy by week",
        "1,000 tickets a week, seed 0. New intents arrive in week 5, policy v2 in week 6.",
        weeks,
        [
            {
                "label": names[a],
                "color": SERIES[i],
                "points": [(r["week"], r[a]["accuracy"]) for r in wk],
            }
            for i, a in enumerate("ABC")
        ],
        "Accuracy",
        0.75,
        0.95,
    )
    line_chart(
        d / "arms-cost.svg",
        "Cost per 1,000 tickets by week",
        "Recorded API cost. C's small model goes live after week 5.",
        weeks,
        [
            {
                "label": names[a],
                "color": SERIES[i],
                "points": [(r["week"], r[a]["cost_per_1000"]) for r in wk],
            }
            for i, a in enumerate("ABC")
        ],
        "$ per 1,000",
        0.0,
        0.32,
        pct=False,
    )
    made += ["arms-accuracy.svg", "arms-cost.svg"]
    lc = summary["finetuning"]["learning_curve_dev"]
    sizes = sorted({p["size"] for p in lc})
    line_chart(
        d / "finetune-learning-curve.svg",
        "Does fine-tuning win with more data?",
        "True labels, nested subsets of the stream; scored on 2,003 dev tickets.",
        sizes,
        [
            {
                "label": lab,
                "color": SERIES[i],
                "points": [(p["size"], p["accuracy"]) for p in lc if p["model"] == k],
            }
            for i, (k, lab) in enumerate((("baseline", "Baseline"), ("finetune", "ModernBERT")))
        ],
        "Accuracy",
        0.3,
        1.0,
        x_label="Training tickets (log scale)",
        log_x=True,
    )
    fw = summary["finetuning"]["weekly_eval"]
    line_chart(
        d / "finetune-weekly.svg",
        "Small models on the weekly eval tickets",
        "Each trained on that week's set (reviewer + Haiku labels).",
        weeks,
        [
            {"label": lab, "color": SERIES[i], "points": [(w, fw.get(k, {}).get(w)) for w in weeks]}
            for i, (k, lab) in enumerate(
                (
                    ("baseline", "Baseline"),
                    ("mpnet", "Fine-tuned mpnet"),
                    ("modernbert_day18", "ModernBERT (Day 18)"),
                )
            )
        ],
        "Accuracy",
        0.4,
        1.0,
        refs=[{"value": summary["finetuning"]["haiku_eval"], "label": "Haiku, no training"}],
    )
    line_chart(
        d / "routing-share.svg",
        "Arm C: share of tickets the small model answers",
        "And how many new-intent tickets it got wrong (it took nearly all of them).",
        weeks,
        [
            {
                "label": "Share to small model",
                "color": SERIES[0],
                "points": [(r["week"], r["C"]["small_share"]) for r in wk],
            },
            {
                "label": "New intents wrong",
                "color": SERIES[1],
                "points": [
                    (r["week"], summary["routing"]["new_intent_wrong_rate"].get(str(r["week"])))
                    for r in wk
                ],
            },
        ],
        "Share",
        0.0,
        1.0,
    )
    made += ["finetune-learning-curve.svg", "finetune-weekly.svg", "routing-share.svg"]
    return made


def main() -> int:
    seed = int(yaml.safe_load((ROOT / "config/run.yaml").read_text())["seeds"][0])
    rng = np.random.default_rng(seed)
    c = json.loads((OUT / "runs" / "sim-both-s0-full.json").read_text())["weeks"]
    summary = {
        "note": "Every number in the write-up comes from this file (make analysis).",
        "arms": arms(rng),
        "finetuning": finetuning(rng),
        "routing": {
            "new_intent_wrong_rate": {
                str(w["week"]): (w["drift_to_small_wrong"] / w["drift_to_small"])
                if w.get("drift_to_small")
                else None
                for w in c
            }
        },
        "seeds": json.loads((OUT / "compare-seeds.json").read_text()),
        "ablation_labels": json.loads((OUT / "ablation-labels.json").read_text()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    made = charts(summary)
    a = summary["arms"]["weeks_3_8"]
    p = lambda v: f"{100 * v:.1f}"  # noqa: E731
    print("weeks 3-8 stream accuracy, 95% bootstrap CI:")
    for k in "ABC":
        x = a["accuracy"][k]
        print(f"  {k}: {p(x['mean'])}% [{p(x['lo'])}, {p(x['hi'])}]  (n={x['n']})")
    for k in ("B_minus_A", "C_minus_A", "C_minus_B"):
        x = a[k]
        print(
            f"  {k.replace('_minus_', ' - ')}: {100 * x['diff']:+.1f} "
            f"[{100 * x['lo']:+.1f}, {100 * x['hi']:+.1f}] points"
        )
    cst = summary["arms"]["weeks_6_8_cost_per_1000"]
    print(
        "weeks 6-8 $ per 1,000: "
        + ", ".join(
            f"{k} {cst[k]['mean']:.3f} [{cst[k]['lo']:.3f}, {cst[k]['hi']:.3f}]" for k in "ABC"
        )
    )
    e = summary["arms"]["exam_week_8"]
    print(
        "week-8 exam: "
        + ", ".join(f"{k} {p(e['accuracy'][k]['mean'])}%" for k in "ABC")
        + f"; C - B {100 * e['C_minus_B']['diff']:+.1f} [{100 * e['C_minus_B']['lo']:+.1f}, "
        f"{100 * e['C_minus_B']['hi']:+.1f}]"
    )
    f = summary["finetuning"]["week8_mpnet_minus_baseline"]
    print(
        f"fine-tuned mpnet - baseline, week-8 eval: {100 * f['diff']:+.1f} "
        f"[{100 * f['lo']:+.1f}, {100 * f['hi']:+.1f}] points"
    )
    print(f"written: docs/results/summary.json and charts/{', '.join(made)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

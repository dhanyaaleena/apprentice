"""Fine-tuning studies: controlled experiments on when fine-tuning beats the baseline.

    make study-push STUDY=learning_curve   # build the data, upload, start the Kaggle notebook
    make study-pull STUDY=learning_curve   # score both models on the dev tickets, write findings

learning_curve: train ModernBERT and the baseline on nested random subsets of the 8,000 stream
tickets (500 ... 8,000) with their TRUE Banking77 labels, and find where the curves cross. This
is an upper bound, not an arm: the simulated bank never has every true label, which is why the
arms train on reviewer + Haiku labels. It answers "would ModernBERT win with more data?".

Model choices are made on the dev tickets only; the weekly eval tickets are kept for the final
report. Results go to the `small_models` table (run_id `study-<name>`) and
docs/decisions/finetune-study-<name>.md.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from memory.embed import Embedder
from sim.banking77 import load_all
from small_model import finetune as ft
from small_model.baseline import file_hash, train
from small_model.dataset import rows_hash
from small_model.evaluate import score
from small_model.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[2]


def study_config(name: str) -> dict[str, Any]:
    cfg = yaml.safe_load((ROOT / "config/run.yaml").read_text())["slow_loop"]["finetune"]
    studies = cfg.get("studies", {})
    if name not in studies:
        raise SystemExit(f"unknown study {name!r}; known: {', '.join(studies)}")
    return studies[name]


def subsets(splits: dict[str, Any], tickets: dict, sizes: list[int], seed: int) -> dict[int, list]:
    """Nested random subsets of the stream with true labels: each size contains the smaller."""
    ids = sorted(t for w in splits["stream_weeks"].values() for t in w)
    random.Random(seed).shuffle(ids)
    out = {}
    for n in sizes:
        out[n] = [
            {
                "ticket_id": t,
                "text": tickets[t].text,
                "label": tickets[t].intent,
                "source": "true_label",
                "week": 0,
                "confidence": None,
                "split": "train",
            }
            for t in sorted(ids[:n])
        ]
    return out


def push(name: str) -> int:
    st = study_config(name)
    splits = json.loads((ROOT / "data/splits/splits.json").read_text())
    tickets = load_all()
    sets = subsets(splits, tickets, st["sizes"], int(st.get("seed", 0)))
    d = ft.new_bundle()
    jobs = []
    for n, rows in sets.items():
        f = f"{name}_n{n}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), d / f)
        jobs.append(
            {
                "id": f"{name}_n{n}",
                "train_file": f,
                "infer_sets": ["dev"],
                "meta": {"size": n, "train_set_sha256": rows_hash(rows)},
            }
        )
    ft.write_infer(d)
    hp = {k: ft.settings()[k] for k in ft.HP_KEYS} | st.get("hp", {})
    bundle = ft.write_manifest(d, f"study:{name}", jobs, hp)
    print(
        f"study {name}: {len(jobs)} jobs ({', '.join(str(n) for n in sets)} tickets), "
        f"bundle {bundle}"
    )
    ft.upload_and_run(d, f"study {name}")
    print(f"started; tell Claude when it finishes, or run `make study-pull STUDY={name}`")
    return 0


def pull(name: str) -> int:
    st = study_config(name)
    got = ft.download(f"study:{name}")
    if got is None:
        return 1
    tmp, summary = got
    splits = json.loads((ROOT / "data/splits/splits.json").read_text())
    tickets = load_all()
    dev = sorted(splits["dev"])
    gold = [tickets[t].intent for t in dev]
    drift = set(splits["drift_intents"])
    sets = subsets(splits, tickets, st["sizes"], int(st.get("seed", 0)))
    run_id = f"study-{name}"
    out = ROOT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    reg = ModelRegistry()
    embedder = Embedder()
    x_dev = embedder.encode([tickets[t].text for t in dev])
    results = []
    for job in summary["jobs"]:
        n = job["size"]
        rows = sets[n]
        if rows_hash(rows) != job["train_set_sha256"]:
            raise SystemExit(f"{job['id']}: Kaggle trained on different rows than rebuilt here")
        # fine-tuned: logits from Kaggle, written once
        dest = out / f"finetune-n{n}.npz"
        if not dest.exists():
            shutil.copy(tmp / f"{job['id']}.npz", dest)
        z = np.load(dest, allow_pickle=False)
        pos = {t: i for i, t in enumerate(z["ticket_ids"].tolist())}
        classes = [str(c) for c in z["classes"]]
        p = ft.softmax(z["logits"][[pos[t] for t in dev]].astype(np.float32))
        pred = [classes[i] for i in p.argmax(axis=1)]
        m_ft = score(gold, pred, p.max(axis=1), drift=drift, known=set(classes))
        m_ft.pop("per_intent")
        reg.save(
            run_id=run_id,
            week=n,
            variant="true_labels",
            kind="finetune",
            path=str(dest.relative_to(ROOT)),
            sha256=file_hash(dest),
            train_set_sha256=job["train_set_sha256"],
            training=job,
            metrics={**m_ft, "eval_set": "dev"},
        )
        # baseline on exactly the same rows, here
        bpath = out / f"baseline-n{n}.npz"
        if bpath.exists():
            from small_model.baseline import LinearModel

            bm, facts = LinearModel.load(bpath), {"train_rows": len(rows)}
        else:
            bm, facts = train(rows, embedder, c=float(st.get("baseline_c", 10.0)))
            bm.save(bpath)
        bpred, bconf = bm.predict(x_dev)
        m_b = score(gold, bpred, bconf, drift=drift, known=set(bm.classes))
        m_b.pop("per_intent")
        reg.save(
            run_id=run_id,
            week=n,
            variant="true_labels",
            kind="baseline",
            path=str(bpath.relative_to(ROOT)),
            sha256=file_hash(bpath),
            train_set_sha256=job["train_set_sha256"],
            training=facts,
            metrics={**m_b, "eval_set": "dev"},
        )
        results.append((n, job, m_b, m_ft))
    return write_findings(name, results, summary)


def write_findings(name: str, results: list, summary: dict[str, Any]) -> int:
    print(
        f"\nstudy {name}: accuracy on the {results[0][2]['tickets']:,} dev tickets "
        "(true labels, nested subsets of the stream)"
    )
    print(f"  {'tickets':>7} {'baseline':>8} {'ModernBERT':>10} {'gap':>6} {'GPU train':>9}")
    cross = None
    for n, job, b, f in results:
        gap = f["accuracy"] - b["accuracy"]
        if cross is None and gap > 0:
            cross = n
        print(
            f"  {n:>7,} {b['accuracy']:>8.1%} {f['accuracy']:>10.1%} {100 * gap:>+6.1f} "
            f"{job['train_seconds']:>8.0f}s"
        )
    n_max, _, b_max, f_max = results[-1]
    gap_max = f_max["accuracy"] - b_max["accuracy"]
    if cross is None:
        finding = (
            f"ModernBERT never overtakes the baseline, even with all {n_max:,} tickets "
            f"and perfect labels ({100 * gap_max:+.1f} points at {n_max:,})."
        )
    else:
        finding = (
            f"ModernBERT overtakes the baseline from about {cross:,} training tickets; at "
            f"{n_max:,} it leads by {100 * gap_max:+.1f} points."
        )
    print(f"\n{finding}")
    hp = summary["hyperparameters"]
    doc = ROOT / "docs" / "decisions" / f"finetune-study-{name.replace('_', '-')}.md"
    lines = [
        f"# Fine-tuning study: {name.replace('_', ' ')}",
        "",
        f"**Finding:** {finding}",
        "",
        "Upper-bound experiment, not an arm: both models train on nested random subsets of the "
        "8,000 stream tickets with their true Banking77 labels (the simulated bank never has "
        "these), and are scored on the 2,003 dev tickets. The weekly eval tickets are not used.",
        "",
        f"ModernBERT: `{hp['model']}`, {hp['epochs']} epochs, lr {hp['lr']}, batch "
        f"{hp['batch_size']}, on Kaggle's free {results[0][1].get('gpu', 'GPU')}. Baseline: "
        "frozen MiniLM embeddings + logistic regression, on a laptop CPU.",
        "",
        "| Training tickets | Baseline | ModernBERT | Gap | ModernBERT GPU train |",
        "|---|---|---|---|---|",
    ]
    for n, job, b, f in results:
        lines.append(
            f"| {n:,} | {100 * b['accuracy']:.1f}% | {100 * f['accuracy']:.1f}% | "
            f"{100 * (f['accuracy'] - b['accuracy']):+.1f} | "
            f"{job['train_seconds']:.0f}s |"
        )
    lines += [
        "",
        "Computed by `make study-pull` from the files in `runs/study-"
        f"{name}/`; recorded in the `small_models` table (run `study-{name}`).",
    ]
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("\n".join(lines) + "\n")
    print(f"findings written to {doc.relative_to(ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("push", "pull"))
    parser.add_argument("--study", default="learning_curve")
    args = parser.parse_args()
    return push(args.study) if args.action == "push" else pull(args.study)


if __name__ == "__main__":
    raise SystemExit(main())

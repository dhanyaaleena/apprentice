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
from small_model.dataset import TrainSetStore, read, rows_hash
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
    if st.get("type") == "weekly_sets":
        return push_weekly(name, st)
    if st.get("type") == "data_mix":
        return push_mix(name, st)
    if st.get("type") == "final":
        return push_final(name, st)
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
    if st.get("type") == "weekly_sets":
        return pull_weekly(name, st)
    if st.get("type") == "data_mix":
        return pull_mix(name, st)
    if st.get("type") == "final":
        return pull_final(name, st)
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


# --- weekly_sets studies: several models/recipes on the real (noisy) weekly training sets ----


def weekly_jobs(st: dict[str, Any]) -> list[dict[str, Any]]:
    """One job per (config, week). A config may limit itself to some weeks."""
    jobs = []
    recipe = st.get("recipe", {})
    for c in st["configs"]:
        hp = {**recipe, **{k: v for k, v in c.items() if k not in ("name", "weeks")}}
        for w in c.get("weeks", st["weeks"]):
            jobs.append(
                {
                    "id": f"{c['name']}_week{w}",
                    "train_file": f"train_week{w}.parquet",
                    "infer_sets": ["dev"],
                    "hp": hp,
                    "meta": {"config": c["name"], "week": w},
                }
            )
    return jobs


def push_weekly(name: str, st: dict[str, Any]) -> int:
    sets = {s["week"]: s for s in TrainSetStore().sets(st["source_run"]) if s["variant"] == "full"}
    d = ft.new_bundle()
    hashes = {}
    for w in st["weeks"]:
        s = sets[w]
        if rows_hash(read(ROOT / s["path"])) != s["sha256"]:
            raise SystemExit(f"{s['path']} does not match its recorded hash")
        shutil.copy(ROOT / s["path"], d / f"train_week{w}.parquet")
        hashes[w] = s["sha256"]
    jobs = weekly_jobs(st)
    for j in jobs:
        j["meta"]["train_set_sha256"] = hashes[j["meta"]["week"]]
    ft.write_infer(d)
    hp = {k: ft.settings()[k] for k in ft.HP_KEYS}
    bundle = ft.write_manifest(d, f"study:{name}", jobs, hp)
    print(f"study {name}: {len(jobs)} jobs ({', '.join(j['id'] for j in jobs)}), bundle {bundle}")
    ft.upload_and_run(d, f"study {name}")
    print(f"started; tell Claude when it finishes, or run `make study-pull STUDY={name}`")
    return 0


def score_logits(path: Path, ids: list[str], gold: list[str], drift: set[str]) -> dict[str, Any]:
    z = np.load(path, allow_pickle=False)
    pos = {t: i for i, t in enumerate(z["ticket_ids"].tolist())}
    classes = [str(c) for c in z["classes"]]
    p = ft.softmax(z["logits"][[pos[t] for t in ids]].astype(np.float32))
    m = score(
        gold, [classes[i] for i in p.argmax(axis=1)], p.max(axis=1), drift=drift, known=set(classes)
    )
    m.pop("per_intent")
    return m


def pull_weekly(name: str, st: dict[str, Any]) -> int:
    got = ft.download(f"study:{name}")
    if got is None:
        return 1
    tmp, summary = got
    splits = json.loads((ROOT / "data/splits/splits.json").read_text())
    tickets = load_all()
    dev = sorted(splits["dev"])
    gold = [tickets[t].intent for t in dev]
    drift = set(splits["drift_intents"])
    src = ROOT / "runs" / st["source_run"] / "small_models"
    run_id = f"study-{name}"
    out = ROOT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    reg = ModelRegistry()
    hashes = {
        s["week"]: s["sha256"]
        for s in TrainSetStore().sets(st["source_run"])
        if s["variant"] == "full"
    }

    # references on the same dev tickets: the baseline and Day 18's ModernBERT recipe
    from small_model.baseline import LinearModel

    x_dev = Embedder().encode([tickets[t].text for t in dev])
    refs: dict[int, dict[str, Any]] = {}
    for w in st["weeks"]:
        bm = LinearModel.load(src / f"baseline-week{w}.npz")
        pred, conf = bm.predict(x_dev)
        mb = score(gold, pred, conf, drift=drift, known=set(bm.classes))
        mb.pop("per_intent")
        refs[w] = {"baseline": mb}
        day18 = src / "finetune" / f"finetune-week{w}.npz"
        if day18.exists():
            refs[w]["modernbert-day18"] = score_logits(day18, dev, gold, drift)
        for variant, m in refs[w].items():
            reg.save(
                run_id=run_id,
                week=w,
                variant=variant,
                kind="reference",
                path=str((src / f"baseline-week{w}.npz").relative_to(ROOT)),
                sha256="",
                train_set_sha256=hashes[w],
                training={},
                metrics={**m, "eval_set": "dev"},
            )

    results = []
    for job in summary["jobs"]:
        w, cfg = job["week"], job["config"]
        if job["train_set_sha256"] != hashes.get(w):
            raise SystemExit(f"{job['id']}: trained on a different set than recorded")
        dest = out / f"{job['id']}.npz"
        if not dest.exists():
            shutil.copy(tmp / f"{job['id']}.npz", dest)
        m = score_logits(dest, dev, gold, drift)
        reg.save(
            run_id=run_id,
            week=w,
            variant=cfg,
            kind="finetune",
            path=str(dest.relative_to(ROOT)),
            sha256=file_hash(dest),
            train_set_sha256=job["train_set_sha256"],
            training=job,
            metrics={**m, "eval_set": "dev"},
        )
        results.append((cfg, w, job, m))
    return write_weekly_findings(name, st, results, refs)


def write_weekly_findings(name: str, st: dict[str, Any], results: list, refs: dict) -> int:
    weeks = st["weeks"]
    p = lambda v: "–" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    ref_names = sorted(refs[weeks[0]], key=lambda r: (r != "baseline", r))
    print(f"\nstudy {name}: dev accuracy (2,003 tickets) on the real weekly training sets")
    head = "  " + f"{'model':<24}" + "".join(f"{'week ' + str(w):>10}" for w in weeks)
    print(head)
    table: dict[str, dict[int, dict]] = {}
    for cfg, w, job, m in results:
        table.setdefault(cfg, {})[w] = {"m": m, "job": job}
    for ref in ref_names:
        print(
            "  "
            + f"{ref + ' (ref)':<24}"
            + "".join(f"{p(refs[w].get(ref, {}).get('accuracy')):>10}" for w in weeks)
        )
    for cfg, by in table.items():
        print(
            "  "
            + f"{cfg:<24}"
            + "".join(f"{p(by[w]['m']['accuracy']) if w in by else '':>10}" for w in weeks)
        )
    last = weeks[-1]
    best_cfg = max(
        (c for c in table if last in table[c]), key=lambda c: table[c][last]["m"]["accuracy"]
    )
    best = table[best_cfg][last]["m"]["accuracy"]
    base = refs[last]["baseline"]["accuracy"]
    finding = (
        f"Best at week {last}: {best_cfg}, {p(best)} on dev vs the baseline's {p(base)} "
        f"({100 * (best - base):+.1f} points)."
    )
    print(f"\n{finding}")
    doc = ROOT / "docs" / "decisions" / f"finetune-study-{name.replace('_', '-')}.md"
    lines = [
        f"# Fine-tuning study: {name}",
        "",
        f"**Finding:** {finding}",
        "",
        f"Real weekly training sets from `{st['source_run']}` (reviewer + Haiku labels), "
        "scored on the 2,003 dev tickets; the eval tickets are not used. Recipe: "
        + ", ".join(f"{k} {v}" for k, v in st.get("recipe", {}).items())
        + ". The epoch kept is the one that did best on each set's own held-out "
        "calibration rows.",
        "",
        "| Model | "
        + " | ".join(f"Week {w}" for w in weeks)
        + f" | Best epoch (week {last}) | GPU train (week {last}) "
        f"| Unknown intents, ≥ 90% sure (week {weeks[0]}) |",
        "|---|" + "---|" * (len(weeks) + 3),
    ]
    for ref in ref_names:
        lines.append(
            f"| {ref} (reference) | "
            + " | ".join(p(refs[w].get(ref, {}).get("accuracy")) for w in weeks)
            + " | – | – | "
            + str(refs[weeks[0]].get(ref, {}).get("unseen_confident", "–"))
            + " |"
        )
    for cfg, by in table.items():
        j = by.get(last, {}).get("job", {})
        first = by.get(weeks[0], {}).get("m", {})
        lines.append(
            f"| {cfg} | "
            + " | ".join(p(by[w]["m"]["accuracy"]) if w in by else "–" for w in weeks)
            + f" | {j.get('best_epoch', '–')} of {j.get('epochs', '–')} | "
            f"{j.get('train_seconds', 0):.0f}s | {first.get('unseen_confident', '–')} |"
        )
    lines += [
        "",
        f"Computed by `make study-pull STUDY={name}` from `runs/study-{name}/`; "
        f"recorded in the `small_models` table (run `study-{name}`).",
    ]
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("\n".join(lines) + "\n")
    print(f"findings written to {doc.relative_to(ROOT)}")
    return 0


# --- data_mix studies: one week, several training-data mixes --------------------------------

MIXES = ("base", "conf80", "rewrites", "both")


def mix_rows(st: dict[str, Any], mix: str) -> list[dict[str, Any]]:
    """Week `st['week']`'s training rows for one data mix; deterministic, so push and pull agree.
    base: the recorded weekly set. conf80: rebuilt with Haiku labels down to 0.80. rewrites/both:
    base/conf80 plus the Haiku rewordings of reviewer-labelled training messages."""
    from agent.trace import TraceStore
    from sim.reviewer import LabelStore
    from small_model import augment
    from small_model.dataset import build_rows

    run, week = st["source_run"], int(st["week"])
    if mix not in MIXES:
        raise SystemExit(f"unknown data mix {mix!r}")
    if mix in ("base", "rewrites"):
        ts = next(
            s for s in TrainSetStore().sets(run) if s["week"] == week and s["variant"] == "full"
        )
        rows = read(ROOT / ts["path"])
        if rows_hash(rows) != ts["sha256"]:
            raise SystemExit(f"{ts['path']} does not match its recorded hash")
    else:
        cfg = yaml.safe_load((ROOT / "config/run.yaml").read_text())["slow_loop"]
        store = TraceStore()
        traces = [{**t, "week": w} for w in range(1, week + 1) for t in store.week_rows(run, w)]
        labels = [lab for lab in LabelStore().labels(run) if lab["week"] <= week]
        rows = build_rows(
            traces, labels, min_conf=0.80, holdout_rate=float(cfg["calibration_holdout"])
        )
    if mix in ("rewrites", "both"):
        # rewrites come from one file (week 8's); keep only those whose source message is a
        # reviewer-labelled training row of THIS week's set, so earlier weeks see no later data
        ok = {r["ticket_id"] for r in rows if r["source"] == "reviewer" and r["split"] == "train"}
        extra = [
            r
            for r in augment.load(run, int(st.get("rewrites_week", week)))
            if r["ticket_id"].rsplit("-r", 1)[0] in ok
        ]
        rows = sorted(rows + extra, key=lambda r: r["ticket_id"])
    return rows


def mix_jobs(st: dict[str, Any]) -> list[dict[str, Any]]:
    recipe = st.get("recipe", {})
    return [
        {
            "id": c["name"],
            "train_file": f"mix_{c['data']}.parquet",
            "infer_sets": ["dev"],
            "hp": {**recipe, **{k: v for k, v in c.items() if k not in ("name", "data")}},
            "meta": {"config": c["name"], "week": int(st["week"]), "data": c["data"]},
        }
        for c in st["configs"]
    ]


def push_mix(name: str, st: dict[str, Any]) -> int:
    d = ft.new_bundle()
    hashes, sizes = {}, {}
    for mix in sorted({c["data"] for c in st["configs"]}):
        rows = mix_rows(st, mix)
        pq.write_table(pa.Table.from_pylist(rows), d / f"mix_{mix}.parquet")
        hashes[mix], sizes[mix] = rows_hash(rows), sum(r["split"] == "train" for r in rows)
    jobs = mix_jobs(st)
    for j in jobs:
        j["meta"]["train_set_sha256"] = hashes[j["meta"]["data"]]
    ft.write_infer(d)
    bundle = ft.write_manifest(d, f"study:{name}", jobs, {k: ft.settings()[k] for k in ft.HP_KEYS})
    print(
        f"study {name}: {len(jobs)} jobs; training rows per mix: "
        + ", ".join(f"{m} {n:,}" for m, n in sizes.items())
        + f"; bundle {bundle}"
    )
    ft.upload_and_run(d, f"study {name}")
    print(f"started; tell Claude when it finishes, or run `make study-pull STUDY={name}`")
    return 0


def pull_mix(name: str, st: dict[str, Any]) -> int:
    got = ft.download(f"study:{name}")
    if got is None:
        return 1
    tmp, summary = got
    from small_model.baseline import LinearModel

    splits = json.loads((ROOT / "data/splits/splits.json").read_text())
    tickets = load_all()
    dev = sorted(splits["dev"])
    gold = [tickets[t].intent for t in dev]
    drift = set(splits["drift_intents"])
    week = int(st["week"])
    src = ROOT / "runs" / st["source_run"] / "small_models"
    run_id = f"study-{name}"
    out = ROOT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    reg = ModelRegistry()
    embedder = Embedder()
    x_dev = embedder.encode([tickets[t].text for t in dev])
    mixes = {m: mix_rows(st, m) for m in sorted({c["data"] for c in st["configs"]})}
    refs: dict[str, dict[str, Any]] = {}
    for mix, rows in mixes.items():  # the baseline on each mix, here
        path = out / f"baseline-{mix}.npz"
        if path.exists():
            bm = LinearModel.load(path)
        else:
            bm, _ = train(rows, embedder, c=float(st.get("baseline_c", 10.0)))
            bm.save(path)
        pred, conf = bm.predict(x_dev)
        m = score(gold, pred, conf, drift=drift, known=set(bm.classes))
        m.pop("per_intent")
        refs["baseline" if mix == "base" else f"baseline-{mix}"] = m
    day18 = src / "finetune" / f"finetune-week{week}.npz"
    if day18.exists():
        refs["modernbert-day18"] = score_logits(day18, dev, gold, drift)
    for variant, m in refs.items():
        reg.save(
            run_id=run_id,
            week=week,
            variant=variant,
            kind="reference",
            path="",
            sha256="",
            train_set_sha256="",
            training={},
            metrics={**m, "eval_set": "dev"},
        )
    results = []
    for job in summary["jobs"]:
        if job["train_set_sha256"] != rows_hash(mixes[job["data"]]):
            raise SystemExit(f"{job['id']}: Kaggle trained on different rows than rebuilt here")
        dest = out / f"{job['id']}.npz"
        if not dest.exists():
            shutil.copy(tmp / f"{job['id']}.npz", dest)
        m = score_logits(dest, dev, gold, drift)
        reg.save(
            run_id=run_id,
            week=week,
            variant=job["config"],
            kind="finetune",
            path=str(dest.relative_to(ROOT)),
            sha256=file_hash(dest),
            train_set_sha256=job["train_set_sha256"],
            training=job,
            metrics={**m, "eval_set": "dev"},
        )
        results.append((job["config"], week, job, m))
    return write_weekly_findings(name, {**st, "weeks": [week]}, results, {week: refs})


# --- final: the chosen setup on every weekly set, extra seeds at the last week, eval once -----


def final_jobs(st: dict[str, Any]) -> list[dict[str, Any]]:
    hp = {**st.get("recipe", {}), **st["model"]}
    last = max(st["weeks"])
    jobs = [
        {
            "id": f"week{w}",
            "train_file": f"final_week{w}.parquet",
            "infer_sets": None,
            "hp": {**hp, "seed": 0},
            "meta": {"week": w, "seed": 0},
        }
        for w in st["weeks"]
    ]
    jobs += [
        {
            "id": f"week{last}_seed{sd}",
            "train_file": f"final_week{last}.parquet",
            "infer_sets": None,
            "hp": {**hp, "seed": sd},
            "meta": {"week": last, "seed": sd},
        }
        for sd in st.get("extra_seeds", [])
    ]
    return jobs


def final_rows(st: dict[str, Any], week: int) -> list[dict[str, Any]]:
    return mix_rows({**st, "week": week, "rewrites_week": int(st["rewrites_week"])}, st["data"])


def push_final(name: str, st: dict[str, Any]) -> int:
    d = ft.new_bundle()
    hashes = {}
    for w in st["weeks"]:
        rows = final_rows(st, w)
        pq.write_table(pa.Table.from_pylist(rows), d / f"final_week{w}.parquet")
        hashes[w] = rows_hash(rows)
        print(f"  week {w}: {sum(r['split'] == 'train' for r in rows):,} training rows")
    jobs = final_jobs(st)
    for j in jobs:
        j["meta"]["train_set_sha256"] = hashes[j["meta"]["week"]]
    ft.write_infer(d)
    bundle = ft.write_manifest(d, f"study:{name}", jobs, {k: ft.settings()[k] for k in ft.HP_KEYS})
    print(f"study {name}: {len(jobs)} jobs ({', '.join(j['id'] for j in jobs)}), bundle {bundle}")
    ft.upload_and_run(d, f"study {name}")
    print(f"started; tell Claude when it finishes, or run `make study-pull STUDY={name}`")
    return 0


def pull_final(name: str, st: dict[str, Any]) -> int:
    """Score every week's model on the weekly eval tickets (the final report, done once) next to
    the baseline, record them in the small_models table under the source run, and decide."""
    got = ft.download(f"study:{name}")
    if got is None:
        return 1
    tmp, summary = got
    splits = json.loads((ROOT / "data/splits/splits.json").read_text())
    tickets = load_all()
    eval_ids = sorted(splits["eval_weekly"])
    gold = [tickets[t].intent for t in eval_ids]
    drift = set(splits["drift_intents"])
    run = st["source_run"]
    out = ROOT / "runs" / run / "small_models" / st["variant"]
    out.mkdir(parents=True, exist_ok=True)
    reg = ModelRegistry()
    results = []
    for job in summary["jobs"]:
        w, sd = job["week"], job["seed"]
        if job["train_set_sha256"] != rows_hash(final_rows(st, w)):
            raise SystemExit(f"{job['id']}: Kaggle trained on different rows than rebuilt here")
        dest = out / f"{job['id']}.npz"
        if not dest.exists():  # written once; holds logits for every stream, eval and dev ticket
            shutil.copy(tmp / f"{job['id']}.npz", dest)
        m = score_logits(dest, eval_ids, gold, drift)
        variant = st["variant"] if sd == 0 else f"{st['variant']}-seed{sd}"
        reg.save(
            run_id=run,
            week=w,
            variant=variant,
            kind="finetune",
            path=str(dest.relative_to(ROOT)),
            sha256=file_hash(dest),
            train_set_sha256=job["train_set_sha256"],
            training=job,
            metrics={**m, "eval_set": "eval"},
        )
        base = reg.get(run, w, "full", "baseline")
        results.append((w, sd, job, m, base["metrics"] if base else None))
    return write_final_findings(name, st, results)


def write_final_findings(name: str, st: dict[str, Any], results: list) -> int:
    p = lambda v: "–" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    need = float(ft.settings()["min_gain"])
    last = max(st["weeks"])
    main = sorted((r for r in results if r[1] == 0), key=lambda r: r[0])
    seeds = [r for r in results if r[0] == last]
    accs = np.array([r[3]["accuracy"] for r in seeds])
    base_last = next(r[4]["accuracy"] for r in main if r[0] == last)
    gain = float(accs.mean() - base_last)
    keep = gain >= need
    verdict = (
        "KEEP: the fine-tuned model becomes the slow loop's small model"
        if keep
        else "DROP: keep the baseline as the slow loop's small model"
    )
    reason = (
        f"Week {last} on the 1,000 eval tickets: fine-tuned {100 * accs.mean():.1f}% "
        f"(± {100 * accs.std(ddof=1) if len(accs) > 1 else 0:.1f} over {len(accs)} seeds) vs "
        f"baseline {100 * base_last:.1f}% ({100 * gain:+.1f} points; the bar is "
        f"+{100 * need:.0f})."
    )
    print(f"\n{name}: weekly eval accuracy (1,000 tickets, never used to choose anything)")
    print(f"  {'week':>4} {'baseline':>8} {'fine-tuned':>10} {'gain':>6} {'unknown, sure':>13}")
    for w, _, _job, m, b in main:
        print(
            f"  {w:>4} {p(b['accuracy'] if b else None):>8} {p(m['accuracy']):>10} "
            f"{100 * (m['accuracy'] - b['accuracy']) if b else 0:>+6.1f} "
            f"{m['unseen_confident']:>5} of {m['unseen_tickets']:<5}"
        )
    print(f"\n{verdict}. {reason}")
    doc = ROOT / "docs" / "decisions" / "finetune-final.md"
    lines = [
        "# Fine-tuning: final model",
        "",
        f"**Decision: {verdict}.** {reason}",
        "",
        f"Setup chosen on the dev tickets in runs 1-2: `{st['model']['model']}` "
        f"({st['model'].get('pooling')} pooling, lr {st['model']['lr']}), "
        + ", ".join(f"{k} {v}" for k, v in st.get("recipe", {}).items())
        + f"; data mix `{st['data']}` (reviewer labels + Haiku labels down to 0.80 + Haiku "
        "rewordings of reviewer-labelled messages reviewed by that week). Scored here once on "
        "the weekly eval tickets, which no step of the study used.",
        "",
        "| Week | Training rows | Baseline | Fine-tuned | Gain | New intents (baseline / "
        "fine-tuned) | Unknown intents, ≥ 90% sure | GPU train |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for w, _, job, m, b in main:
        lines.append(
            f"| {w} | {job['train_rows']:,} | {p(b['accuracy'] if b else None)} | "
            f"{p(m['accuracy'])} | {100 * (m['accuracy'] - b['accuracy']) if b else 0:+.1f} | "
            f"{p(b['drift_accuracy'] if b else None)} / {p(m['drift_accuracy'])} | "
            f"{m['unseen_confident']} of {m['unseen_tickets']} | {job['train_seconds']:.0f}s |"
        )
    lines += [
        "",
        f"Week {last} seeds: "
        + ", ".join(
            f"seed {sd} {p(m['accuracy'])}" for _, sd, _, m, _ in sorted(seeds, key=lambda r: r[1])
        ),
        "",
        f"Logits for every stream, eval and dev ticket are kept in "
        f"`runs/{st['source_run']}/small_models/{st['variant']}/` for routing; recorded in the "
        "`small_models` table.",
    ]
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("\n".join(lines) + "\n")
    print(f"decision written to {doc.relative_to(ROOT)}")
    return 0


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

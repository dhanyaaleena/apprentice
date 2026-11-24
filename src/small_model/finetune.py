"""Day 18: fine-tune an encoder (ModernBERT-base) on Kaggle's free GPU, then compare it with the
baseline here.

    make finetune-push     # upload training sets + texts (private Kaggle dataset), start notebook
    make finetune-status   # is it still running?
    make finetune-pull     # download logits, score on the weekly eval sample, write the decision

What goes to Kaggle: the weekly training sets (reviewer + Haiku labels) and the texts of the
stream, weekly-eval and dev tickets, with no true intents. The notebook
(src/small_model/kaggle_kernel.py) returns logits for every one of those tickets per week; all
scoring happens locally from those files, so the metrics come from run files, not from Kaggle.
The Kaggle CLI runs through uv (`uvx --with six kaggle`); it is a tool, not a project dependency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from sim.banking77 import load_all
from small_model.dataset import TrainSetStore, read, rows_hash
from small_model.evaluate import score
from small_model.registry import ModelRegistry
from small_model.run_dataset import DEFAULT_RUN

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "kaggle"  # gitignored


def kaggle(*args: str, capture: bool = True) -> str:
    cmd = shlex.split(os.environ.get("KAGGLE_CMD", "uvx --with six kaggle")) + list(args)
    r = subprocess.run(cmd, capture_output=capture, text=True, cwd="/tmp")
    if r.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout


def username() -> str:
    for line in kaggle("config", "view").splitlines():
        if line.strip().startswith("- username:"):
            return line.split(":", 1)[1].strip()
    raise RuntimeError("no Kaggle username configured")


def settings() -> dict[str, Any]:
    cfg = yaml.safe_load((ROOT / "config/run.yaml").read_text())
    return cfg["slow_loop"]["finetune"] | {"seed": int(cfg["seeds"][0])}


# --- push -------------------------------------------------------------------------------------


HP_KEYS = ("model", "epochs", "lr", "batch_size", "max_length", "seed")


def new_bundle() -> Path:
    d = WORK / "dataset"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def write_infer(d: Path) -> None:
    """Texts (no labels) of the stream, weekly-eval and dev tickets, tagged with their set."""
    splits = json.loads((ROOT / "data/splits/splits.json").read_text())
    tickets = load_all()
    rows, seen = [], set()
    groups = [
        ("stream", [t for w in splits["stream_weeks"].values() for t in w]),
        ("eval", sorted(splits["eval_weekly"])),
        ("dev", sorted(splits["dev"])),
    ]
    for name, ids in groups:
        for t in ids:
            if t not in seen:
                seen.add(t)
                rows.append({"ticket_id": t, "text": tickets[t].text, "set": name})
    pq.write_table(pa.Table.from_pylist(rows), d / "infer.parquet")


def write_manifest(
    d: Path, kind: str, jobs: list[dict[str, Any]], hp: dict[str, Any], **extra: Any
) -> str:
    """The bundle id is a hash of the manifest; the notebook echoes it, so `pull` can tell
    whether a run used this upload or an older one."""
    body = {"kind": kind, "jobs": jobs, "hyperparameters": hp, **extra}
    bundle = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
    (d / "manifest.json").write_text(json.dumps({**body, "bundle_id": bundle}, indent=1))
    (WORK / "last_bundle.json").write_text(json.dumps({"kind": kind, "bundle_id": bundle}))
    return bundle


def build_dataset(run_id: str, ft: dict[str, Any]) -> Path:
    sets = [s for s in TrainSetStore().sets(run_id) if s["variant"] == "full"]
    if not sets:
        raise SystemExit(f"no training sets for {run_id}: run `make train-sets` first")
    d = new_bundle()
    jobs = []
    for s in sets:
        rows = read(ROOT / s["path"])
        if rows_hash(rows) != s["sha256"]:
            raise SystemExit(f"{s['path']} does not match its recorded hash")
        shutil.copy(ROOT / s["path"], d / f"train_week{s['week']}.parquet")
        jobs.append(
            {
                "id": f"week{s['week']}",
                "train_file": f"train_week{s['week']}.parquet",
                "meta": {"week": s["week"], "train_set_sha256": s["sha256"]},
            }
        )
    write_infer(d)
    write_manifest(d, "weekly", jobs, {k: ft[k] for k in HP_KEYS}, run_id=run_id)
    return d


def upload_and_run(d: Path, message: str) -> None:
    """Upload the bundle as a new version of the private dataset, wait until Kaggle has
    processed it, then start the notebook on it."""
    ft = settings()
    user = username()
    ds_id = f"{user}/{ft['dataset']}"
    (d / "dataset-metadata.json").write_text(
        json.dumps({"title": ft["dataset"], "id": ds_id, "licenses": [{"name": "other"}]})
    )
    exists = ft["dataset"] in kaggle("datasets", "list", "--mine", "--csv")
    if exists:
        kaggle("datasets", "version", "-p", str(d), "-m", message, "-r", "zip")
    else:
        kaggle("datasets", "create", "-p", str(d), "-r", "zip")  # private by default
    print(f"dataset {ds_id}: {'new version' if exists else 'created (private)'}; processing")
    for _ in range(60):  # a short, bounded wait for this upload, not a job poll
        if "ready" in kaggle("datasets", "status", ds_id).lower():
            break
        time.sleep(5)
    else:
        raise SystemExit("the dataset did not become ready in 5 minutes; push again later")

    k = WORK / "kernel"
    k.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).with_name("kaggle_kernel.py"), k / "kernel.py")
    (k / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{user}/{ft['kernel']}",
                "title": ft["kernel"],
                "code_file": "kernel.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "dataset_sources": [ds_id],
                "competition_sources": [],
                "kernel_sources": [],
            }
        )
    )
    print(kaggle("kernels", "push", "-p", str(k)).strip())


def push(run_id: str) -> int:
    d = build_dataset(run_id, settings())
    upload_and_run(d, f"weekly training sets for {run_id}")
    print("started; check with `make finetune-status`, then `make finetune-pull`")
    return 0


def download(expect_kind: str) -> tuple[Path, dict[str, Any]] | None:
    """Fetch the finished notebook's files; None if it isn't finished. Checks the run used the
    last bundle uploaded from here."""
    ft = settings()
    kid = f"{username()}/{ft['kernel']}"
    state = kaggle("kernels", "status", kid)
    if "complete" not in state.lower():
        print(state.strip())
        print(
            "not finished yet"
            if "error" not in state.lower()
            else f"the notebook failed; see its log on kaggle.com/code/{kid}"
        )
        return None
    tmp = WORK / "output"
    if tmp.exists():
        shutil.rmtree(tmp)
    kaggle("kernels", "output", kid, "-p", str(tmp))
    summary = json.loads((tmp / "summary.json").read_text())
    if summary.get("kind", "weekly") != expect_kind:
        raise SystemExit(
            f"the last Kaggle run was a {summary.get('kind')!r} run, not {expect_kind!r}"
        )
    last = WORK / "last_bundle.json"
    if last.exists() and summary.get("bundle_id"):
        want = json.loads(last.read_text())["bundle_id"]
        if summary["bundle_id"] != want:
            raise SystemExit(
                f"the Kaggle run used bundle {summary['bundle_id']}, but the last "
                f"upload was {want}: it ran on stale data; push again"
            )
    return tmp, summary


def status() -> int:
    ft = settings()
    print(kaggle("kernels", "status", f"{username()}/{ft['kernel']}").strip())
    return 0


# --- pull, score, decide ------------------------------------------------------------------------


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def pull(run_id: str) -> int:
    got = download("weekly")
    if got is None:
        return 1
    tmp, summary = got
    out = ROOT / "runs" / run_id / "small_models" / "finetune"
    out.mkdir(parents=True, exist_ok=True)

    splits = json.loads((ROOT / "data/splits/splits.json").read_text())
    tickets = load_all()
    eval_ids = sorted(splits["eval_weekly"])
    gold = [tickets[t].intent for t in eval_ids]
    drift = set(splits["drift_intents"])
    registry = ModelRegistry()
    hashes = {
        str(s["week"]): s["sha256"] for s in TrainSetStore().sets(run_id) if s["variant"] == "full"
    }
    rows = []
    for w in summary.get("jobs") or summary["weeks"]:
        week = w["week"]
        if w["train_set_sha256"] != hashes.get(str(week)):
            print(
                f"week {week}: trained on a different training set than recorded", file=sys.stderr
            )
            return 1
        dest = out / f"finetune-week{week}.npz"
        if not dest.exists():  # write once
            shutil.copy(tmp / f"week{week}.npz", dest)
        z = np.load(dest, allow_pickle=False)
        pos = {t: i for i, t in enumerate(z["ticket_ids"].tolist())}
        classes = [str(c) for c in z["classes"]]
        p = softmax(z["logits"][[pos[t] for t in eval_ids]].astype(np.float32))
        pred = [classes[i] for i in p.argmax(axis=1)]
        metrics = score(gold, pred, p.max(axis=1), drift=drift, known=set(classes))
        from small_model.baseline import file_hash

        registry.save(
            run_id=run_id,
            week=week,
            variant="full",
            kind="finetune",
            path=str(dest.relative_to(ROOT)),
            sha256=file_hash(dest),
            train_set_sha256=w["train_set_sha256"],
            training={**w, **summary["hyperparameters"]},
            metrics=metrics,
        )
        base = registry.get(run_id, week, "full", "baseline")
        rows.append((week, w, metrics, base["metrics"] if base else None, base))
    return decide(run_id, rows, settings())


def decide(run_id: str, rows: list, ft: dict[str, Any]) -> int:
    print(f"\n{run_id}: fine-tuned {ft['model']} vs the baseline, 1,000 weekly-eval tickets")
    print(f"  {'week':>4} {'baseline':>8} {'fine-tuned':>10} {'gain':>6} {'GPU train':>9}")
    gains = []
    for week, w, m, b, _ in rows:
        gain = m["accuracy"] - b["accuracy"] if b else None
        gains.append(gain)
        print(
            f"  {week:>4} {b['accuracy'] if b else 0:>8.1%} {m['accuracy']:>10.1%} "
            f"{'' if gain is None else f'{100 * gain:+.1f}':>6} {w['train_seconds']:>8.0f}s"
        )
    last_week, last_w, last_m, last_b, _ = rows[-1]
    mean_gain = float(np.mean([g for g in gains if g is not None]))
    need = float(ft["min_gain"])
    keep = last_b is not None and last_m["accuracy"] - last_b["accuracy"] >= need
    gpu_min = sum(w["train_seconds"] for _, w, *_ in rows) / 60
    verdict = (
        "KEEP the fine-tuned encoder" if keep else "DROP the fine-tuned encoder; keep the baseline"
    )
    reason = (
        f"Week {last_week}: fine-tuned {last_m['accuracy']:.1%} vs baseline "
        f"{last_b['accuracy']:.1%} ({100 * (last_m['accuracy'] - last_b['accuracy']):+.1f} points; "
        f"the bar is +{100 * need:.0f}). Mean gain over weeks "
        f"{rows[0][0]}-{last_week}: {100 * mean_gain:+.1f} points."
    )
    print(f"\n{verdict}. {reason}")
    doc = ROOT / "docs" / "decisions" / "day18-encoder.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Day 18: fine-tuned encoder vs baseline",
        "",
        f"**Decision: {verdict}.** {reason}",
        "",
        f"Rule (config/run.yaml `slow_loop.finetune.min_gain`): keep the encoder only if it beats "
        f"the baseline by at least {100 * need:.0f} points on the weekly eval sample with the "
        f"latest training set, since it costs a GPU to train every week and is slower to run.",
        "",
        f"Training sets: `{run_id}`, reviewer + Haiku labels (confidence >= 0.90). Eval: the "
        f"1,000 weekly-eval tickets (never trained on). Model: `{ft['model']}`, {ft['epochs']} "
        f"epochs, lr {ft['lr']}, batch {ft['batch_size']}, on Kaggle's free {last_w['gpu']} "
        f"({gpu_min:.0f} GPU-minutes for all weeks).",
        "",
        "| Week | Train rows | Baseline | Fine-tuned | Gain | New intents (baseline / fine-tuned) "
        "| GPU train |",
        "|---|---|---|---|---|---|---|",
    ]

    def pct(v: float | None) -> str:
        return "–" if v is None else f"{100 * v:.1f}%"

    for week, w, m, b, _ in rows:
        gain = "–" if not b else f"{100 * (m['accuracy'] - b['accuracy']):+.1f}"
        lines.append(
            f"| {week} | {w['train_rows']:,} | {pct(b['accuracy'] if b else None)} | "
            f"{pct(m['accuracy'])} | "
            f"{gain} | "
            f"{pct(b['drift_accuracy'] if b else None)} / {pct(m['drift_accuracy'])} | "
            f"{w['train_seconds']:.0f}s |"
        )
    lines += [
        "",
        "Numbers are computed by `make finetune-pull` from the logits files in "
        f"`runs/{run_id}/small_models/finetune/` and recorded in the `small_models` table.",
    ]
    doc.write_text("\n".join(lines) + "\n")
    print(f"decision written to {doc.relative_to(ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("push", "status", "pull"))
    parser.add_argument("--run", default=DEFAULT_RUN)
    args = parser.parse_args()
    if args.action == "push":
        return push(args.run)
    if args.action == "status":
        return status()
    return pull(args.run)


if __name__ == "__main__":
    raise SystemExit(main())

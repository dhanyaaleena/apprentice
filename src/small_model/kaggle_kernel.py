"""Runs ON KAGGLE (free GPU), not locally: fine-tune an encoder on each weekly training set.

Standalone on purpose (no project imports). It reads the dataset uploaded by
`make finetune-push` or `make study-push`: manifest.json (a list of jobs), the training files
and infer.parquet. Each job fine-tunes a fresh model on one training file's `train` rows, then
writes the logits for the tickets in the job's inference sets (stream, eval, dev; no true labels
are uploaded for those) to /kaggle/working/<job id>.npz. Everything else, scoring
included, happens locally from those files.
"""

from __future__ import annotations

import glob
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch


def ensure_transformers(min_version: str = "4.48.0") -> None:
    import importlib

    try:
        import transformers
        from packaging.version import Version

        if Version(transformers.__version__) >= Version(min_version):
            return
    except ImportError:
        pass
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", f"transformers>={min_version}"], check=True
    )
    importlib.invalidate_caches()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    ensure_transformers()
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    input_dir = os.environ.get("KERNEL_INPUT", "/kaggle/input")  # overridable for a local dry run
    found = glob.glob(f"{input_dir}/**/manifest.json", recursive=True)
    if not found:
        raise SystemExit(f"manifest.json not found under {input_dir}")
    root = os.path.dirname(found[0])
    with open(found[0]) as f:
        manifest = json.load(f)
    base_hp = manifest["hyperparameters"]
    out_dir = os.environ.get("KERNEL_OUTPUT", "/kaggle/working")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    jobs = manifest["jobs"]
    print(f"device {gpu}; model {base_hp['model']}; {len(jobs)} jobs", flush=True)

    infer_all = pd.read_parquet(os.path.join(root, "infer.parquet"))
    tok = AutoTokenizer.from_pretrained(base_hp["model"])
    summary = []
    for job in jobs:
        hp = {**base_hp, **job.get("hp", {})}
        row = run_job(
            job,
            hp,
            root,
            out_dir,
            infer_all,
            tok,
            AutoConfig,
            AutoModelForSequenceClassification,
            device,
        )
        row["gpu"] = gpu
        summary.append(row)
        print(json.dumps(row), flush=True)

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(
            {
                "kind": manifest.get("kind", "weekly"),
                "bundle_id": manifest.get("bundle_id"),
                "hyperparameters": base_hp,
                "jobs": summary,
            },
            f,
            indent=1,
        )
    print("done", flush=True)


def run_job(job, hp, root, out_dir, infer_all, tok, AutoConfig, AutoModel, device):  # noqa: N803
    """Train one model on one training file; write logits for the job's inference sets."""
    seed_all(hp["seed"])
    df = pd.read_parquet(os.path.join(root, job["train_file"]))
    df = df[df["split"] == "train"].reset_index(drop=True)
    sets = job.get("infer_sets")
    infer = infer_all if not sets else infer_all[infer_all["set"].isin(sets)].reset_index(drop=True)
    classes = sorted(df["label"].unique())
    idx = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([idx[c] for c in df["label"]])
    config = AutoConfig.from_pretrained(hp["model"], num_labels=len(classes))
    if hasattr(config, "reference_compile"):  # older ModernBERT code: skip torch.compile
        config.reference_compile = False
    model = AutoModel.from_pretrained(hp["model"], config=config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=0.01)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=float(hp.get("label_smoothing", 0.0)))
    steps_per_epoch = math.ceil(len(df) / hp["batch_size"])
    total = steps_per_epoch * hp["epochs"]
    warm = max(1, int(0.1 * total))

    def lr_at(s: int) -> float:
        return min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    use_amp = device == "cuda"
    if hasattr(torch.amp, "GradScaler"):  # torch >= 2.3
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    def encode(texts):
        return tok(
            texts, padding=True, truncation=True, max_length=hp["max_length"], return_tensors="pt"
        ).to(device)

    texts = df["text"].tolist()
    t0 = time.time()
    model.train()
    step, losses = 0, [0.0]
    for epoch in range(hp["epochs"]):
        order = np.random.permutation(len(df))
        losses = []
        for b in range(0, len(order), hp["batch_size"]):
            sel = order[b : b + hp["batch_size"]]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**encode([texts[i] for i in sel])).logits
            loss = loss_fn(logits.float(), y[sel].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            losses.append(loss.item())
        print(f"{job['id']} epoch {epoch + 1}: loss {np.mean(losses):.4f}", flush=True)
    train_s = time.time() - t0

    model.eval()
    t1 = time.time()
    out = np.zeros((len(infer), len(classes)), dtype=np.float32)
    texts = infer["text"].tolist()
    with torch.no_grad():
        for i in range(0, len(texts), 256):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                z = model(**encode(texts[i : i + 256])).logits
            out[i : i + len(z)] = z.float().cpu().numpy()
    infer_s = time.time() - t1
    np.savez_compressed(
        os.path.join(out_dir, f"{job['id']}.npz"),
        ticket_ids=np.array(infer["ticket_id"].tolist()),
        classes=np.array(classes),
        logits=out.astype(np.float16),
    )
    result = {
        **job.get("meta", {}),
        "id": job["id"],
        "train_rows": len(df),
        "classes": len(classes),
        "steps": step,
        "train_seconds": round(train_s, 1),
        "infer_seconds": round(infer_s, 1),
        "infer_tickets": len(infer),
        "final_loss": float(np.mean(losses)),
        "hp": hp,
    }
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    main()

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
    models = sorted({job.get("hp", {}).get("model", base_hp["model"]) for job in jobs})
    print(f"device {gpu}; {len(jobs)} jobs; models {', '.join(models)}", flush=True)

    infer_all = pd.read_parquet(os.path.join(root, "infer.parquet"))
    summary = []
    for job in jobs:
        hp = {**base_hp, **job.get("hp", {})}
        row = run_job(
            job,
            hp,
            root,
            out_dir,
            infer_all,
            AutoTokenizer,
            AutoConfig,
            AutoModelForSequenceClassification,
            device,
        )
        row["gpu"] = gpu
        if device == "cuda":  # the job's model is gone once run_job returns
            torch.cuda.empty_cache()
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


class PooledClassifier(torch.nn.Module):
    """Encoder + pooling + a linear layer. `pooling`: "cls" (first token) or "mean" (average
    over real tokens), whichever the encoder was pre-trained to produce sentence vectors with."""

    def __init__(self, encoder, hidden: int, n_classes: int, pooling: str):
        super().__init__()
        self.encoder, self.pooling = encoder, pooling
        self.dropout = torch.nn.Dropout(0.1)
        self.head = torch.nn.Linear(hidden, n_classes)

    def forward(self, input_ids, attention_mask, **kw):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pooling == "cls":
            v = h[:, 0]
        else:
            m = attention_mask.unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.head(self.dropout(v))


def build_model(hp, n_classes, AutoConfig, AutoModelForSeq, device):  # noqa: N803
    from transformers import AutoModel

    config = AutoConfig.from_pretrained(hp["model"], num_labels=n_classes)
    if hasattr(config, "reference_compile"):  # older ModernBERT code: skip torch.compile
        config.reference_compile = False
    if hp.get("pooling"):
        enc = AutoModel.from_pretrained(hp["model"], config=config)
        model = PooledClassifier(enc, config.hidden_size, n_classes, hp["pooling"])
        return model.to(device), lambda out: out
    model = AutoModelForSeq.from_pretrained(hp["model"], config=config)
    return model.to(device), lambda out: out.logits


def run_job(job, hp, root, out_dir, infer_all, AutoTokenizer, AutoConfig, AutoModelForSeq, device):  # noqa: N803
    """Train one model on one training file; write logits for the job's inference sets.

    Recipe options (all optional): `min_steps` / `max_epochs` (train at least that many steps),
    `label_smoothing`, `pooling` (use a pooled head), `select_on: "calib"` (keep the epoch that
    does best on the file's own held-out calibration rows; never dev or eval)."""
    seed_all(hp["seed"])
    full = pd.read_parquet(os.path.join(root, job["train_file"]))
    df = full[full["split"] == "train"].reset_index(drop=True)
    calib = full[full["split"] == "calib"].reset_index(drop=True)
    sets = job.get("infer_sets")
    infer = infer_all if not sets else infer_all[infer_all["set"].isin(sets)].reset_index(drop=True)
    classes = sorted(df["label"].unique())
    idx = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([idx[c] for c in df["label"]])
    tok = AutoTokenizer.from_pretrained(hp["model"])
    model, logits_of = build_model(hp, len(classes), AutoConfig, AutoModelForSeq, device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=0.01)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=float(hp.get("label_smoothing", 0.0)))
    steps_per_epoch = math.ceil(len(df) / hp["batch_size"])
    epochs = hp["epochs"]
    if hp.get("min_steps"):
        epochs = max(epochs, math.ceil(hp["min_steps"] / steps_per_epoch))
    epochs = min(epochs, hp.get("max_epochs", epochs))
    total = steps_per_epoch * epochs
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
        enc = tok(
            texts, padding=True, truncation=True, max_length=hp["max_length"], return_tensors="pt"
        ).to(device)
        return {k: v for k, v in enc.items() if k in ("input_ids", "attention_mask")}

    def predict(texts):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 256):
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    out.append(logits_of(model(**encode(texts[i : i + 256]))).float().cpu().numpy())
        model.train()
        return np.concatenate(out) if out else np.zeros((0, len(classes)), dtype=np.float32)

    select = hp.get("select_on") == "calib" and len(calib) > 0
    calib_y = np.array([idx.get(c, -1) for c in calib["label"]]) if select else None
    texts = df["text"].tolist()
    t0 = time.time()
    model.train()
    step, losses, history = 0, [0.0], []
    best_acc, best_epoch, best_state = -1.0, epochs, None
    for epoch in range(epochs):
        order = np.random.permutation(len(df))
        losses = []
        for b in range(0, len(order), hp["batch_size"]):
            sel = order[b : b + hp["batch_size"]]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = logits_of(model(**encode([texts[i] for i in sel])))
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
        line = f"{job['id']} epoch {epoch + 1}/{epochs}: loss {np.mean(losses):.4f}"
        if select:
            acc = float((predict(calib["text"].tolist()).argmax(1) == calib_y).mean())
            history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "calib_acc": acc})
            line += f", calib {acc:.3f}"
            if acc > best_acc:  # keep a CPU copy of the best epoch's weights
                best_acc, best_epoch = acc, epoch + 1
                best_state = {
                    k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                }
        print(line, flush=True)
    train_s = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    t1 = time.time()
    logits_best = predict(infer["text"].tolist())  # once, with the kept epoch's weights
    infer_s = time.time() - t1

    np.savez_compressed(
        os.path.join(out_dir, f"{job['id']}.npz"),
        ticket_ids=np.array(infer["ticket_id"].tolist()),
        classes=np.array(classes),
        logits=logits_best.astype(np.float16),
    )
    result = {
        **job.get("meta", {}),
        "id": job["id"],
        "train_rows": len(df),
        "calib_rows": len(calib),
        "classes": len(classes),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_calib_acc": best_acc if select else None,
        "history": history,
        "steps": step,
        "train_seconds": round(train_s, 1),
        "infer_seconds": round(infer_s, 1),
        "infer_tickets": len(infer),
        "final_loss": float(np.mean(losses)),
        "hp": hp,
    }
    return result


if __name__ == "__main__":
    main()

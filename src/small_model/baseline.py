"""The baseline small model: frozen sentence embeddings + logistic regression (PLAN.md Core 2).

"Baseline: frozen sentence embeddings plus logistic regression. It takes minutes and sets the
bar." The embedder is the same free local model the fast loop uses (all-MiniLM-L6-v2); only the
linear layer on top is trained, on the `train` rows of a weekly training set (never the
calibration holdout).

A trained model is a write-once .npz (classes, weights, bias, embedder name): plain arrays, no
pickle, so loading one can't run code and its hash is stable. Predictions are softmax
probabilities; confidence calibration and routing come on Day 19.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from memory.embed import Embedder


@dataclass
class LinearModel:
    classes: list[str]
    weights: np.ndarray  # (n_classes, dim)
    bias: np.ndarray  # (n_classes,)
    embedder: str

    def scores(self, x: np.ndarray) -> np.ndarray:
        z = x @ self.weights.T + self.bias
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> tuple[list[str], np.ndarray]:
        p = self.scores(x)
        idx = p.argmax(axis=1)
        return [self.classes[i] for i in idx], p[np.arange(len(idx)), idx]

    def save(self, path: Path) -> str:
        """Write once; returns the file's sha256."""
        if path.exists():
            raise FileExistsError(f"{path} exists; a model is never overwritten")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(
            tmp,
            classes=np.array(self.classes),
            weights=self.weights,
            bias=self.bias,
            embedder=np.array(self.embedder),
        )
        tmp.replace(path)
        return file_hash(path)

    @classmethod
    def load(cls, path: Path) -> LinearModel:
        d = np.load(path, allow_pickle=False)
        return cls([str(c) for c in d["classes"]], d["weights"], d["bias"], str(d["embedder"]))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(
    rows: Sequence[dict[str, Any]], embedder: Embedder, *, c: float = 10.0, seed: int = 0
) -> tuple[LinearModel, dict[str, Any]]:
    """Fit on the `train` rows. Returns the model and training facts."""
    from sklearn.linear_model import LogisticRegression

    train_rows = [r for r in rows if r["split"] == "train"]
    t0 = time.time()
    x = embedder.encode([r["text"] for r in train_rows])
    y = [r["label"] for r in train_rows]
    clf = LogisticRegression(C=c, max_iter=3000, random_state=seed)
    clf.fit(x, y)
    w, b = clf.coef_.astype(np.float32), clf.intercept_.astype(np.float32)
    if len(clf.classes_) == 2:  # binary: one row of weights for the second class
        w, b = np.vstack([np.zeros_like(w), w]), np.concatenate([np.zeros_like(b), b])
    model = LinearModel([str(k) for k in clf.classes_], w, b, embedder.model)
    return model, {
        "train_rows": len(train_rows),
        "classes": len(model.classes),
        "seconds": round(time.time() - t0, 2),
        "c": c,
    }

"""Routing (PLAN.md Core 2, "Routing"; Day 19).

"Calibrate the small model's confidence on 20% of the reviewed labels, held out from training
(temperature scaling). If confidence clears a threshold, the small model's intent is used and a
cheap model drafts the reply from the policy section. Otherwise the large model handles the whole
ticket. Pick the threshold on that held-out slice, so routed accuracy stays within 0.5 points of
the large model's. Report coverage."

The small model is any of: the baseline (embeddings + logistic regression), a fine-tuned model
whose logits were saved for every ticket on Kaggle, or a weighted mix of the two (chosen on dev:
50/50, see docs/decisions/finetune-final.md). A router is saved write-once as JSON.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from memory.embed import Embedder
from small_model.baseline import LinearModel


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class SmallModel:
    """Probabilities over intents for tickets, from a baseline, saved logits, or a mix."""

    def __init__(
        self,
        name: str,
        *,
        baseline: Path | None = None,
        logits: Path | None = None,
        weight: float = 0.5,  # share of the fine-tuned model in a mix
        embedder: Embedder | None = None,
    ):
        if baseline is None and logits is None:
            raise ValueError("a small model needs a baseline, saved logits, or both")
        self.name, self.weight = name, weight
        self.base = LinearModel.load(baseline) if baseline else None
        self.embedder = embedder or (Embedder() if baseline else None)
        self._z = self._pos = None
        classes = self.base.classes if self.base else None
        if logits:
            z = np.load(logits, allow_pickle=False)
            self._z = z["logits"]
            self._pos = {t: i for i, t in enumerate(z["ticket_ids"].tolist())}
            self._lc = [str(c) for c in z["classes"]]
            classes = sorted(set(classes or []) | set(self._lc))
        self.classes: list[str] = list(classes)
        # a model gives zero probability to an intent it was never trained on
        self._map = {
            name: [self.classes.index(c) for c in cl]
            for name, cl in (
                ("logits", getattr(self, "_lc", None)),
                ("base", self.base.classes if self.base else None),
            )
            if cl
        }
        self.sources = {
            "baseline": str(baseline) if baseline else None,
            "logits": str(logits) if logits else None,
            "weight": weight,
        }

    def _widen(self, p: np.ndarray, which: str) -> np.ndarray:
        out = np.zeros((len(p), len(self.classes)), dtype=np.float32)
        out[:, self._map[which]] = p
        return out

    def probs(self, ticket_ids: Sequence[str], texts: Sequence[str]) -> np.ndarray:
        parts = []
        if self._z is not None:
            missing = [t for t in ticket_ids if t not in self._pos]
            if missing:
                raise KeyError(f"no saved logits for {len(missing)} tickets, e.g. {missing[0]}")
            z = self._z[[self._pos[t] for t in ticket_ids]].astype(np.float32)
            parts.append(self._widen(softmax(z), "logits"))
        if self.base is not None:
            parts.append(self._widen(self.base.scores(self.embedder.encode(list(texts))), "base"))
        if len(parts) == 2:
            return self.weight * parts[0] + (1 - self.weight) * parts[1]
        return parts[0]


# --- temperature scaling --------------------------------------------------------------------


def apply_temperature(p: np.ndarray, t: float) -> np.ndarray:
    """p ** (1/T), renormalised: softmax(log p / T). T > 1 softens, T < 1 sharpens; the top
    intent never changes, only how sure the model says it is."""
    return softmax(np.log(np.clip(p, 1e-12, 1.0)) / t)


def fit_temperature(p: np.ndarray, y: Sequence[int]) -> float:
    """The T that minimises negative log-likelihood of the true labels (y = -1 for an intent
    the model doesn't know; those rows are skipped)."""
    y = np.asarray(y)
    keep = y >= 0
    if not keep.any():
        return 1.0
    p, y = p[keep], y[keep]

    def nll(t: float) -> float:
        q = apply_temperature(p, t)
        return float(-np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1.0)).mean())

    grid = np.exp(np.linspace(np.log(0.05), np.log(20.0), 241))
    best = min(grid, key=nll)
    lo, hi = best / 1.03, best * 1.03  # refine around the best grid point
    return float(min(np.linspace(lo, hi, 41), key=nll))


# --- threshold ------------------------------------------------------------------------------


@dataclass
class Threshold:
    threshold: float
    coverage: float  # share of tickets the small model handles
    routed_accuracy: float  # small model above the threshold, large model below
    large_accuracy: float  # the large model on every ticket
    small_accuracy_covered: float | None  # the small model on the tickets it takes
    tickets: int
    max_gap: float


def choose_threshold(
    conf: Sequence[float],
    small_ok: Sequence[bool],
    large_ok: Sequence[bool],
    max_gap: float = 0.005,
    allowed: Sequence[bool] | None = None,
) -> Threshold:
    """The lowest threshold (most tickets to the small model) whose routed accuracy stays within
    `max_gap` of the large model's. Ties in confidence move together. Tickets not `allowed`
    (the per-intent guard) always go to the large model."""
    conf, s, g = np.asarray(conf, float), np.asarray(small_ok, bool), np.asarray(large_ok, bool)
    ok = np.ones(len(conf), bool) if allowed is None else np.asarray(allowed, bool)
    n = len(conf)
    large = float(g.mean()) if n else 0.0
    best = Threshold(1.01, 0.0, large, large, None, n, max_gap)  # nothing qualifies: route none
    for t in sorted(set(conf.tolist())):
        take = (conf >= t) & ok
        routed = float(np.where(take, s, g).mean())
        if routed >= large - max_gap - 1e-12:
            return Threshold(
                float(t),
                float(take.mean()),
                routed,
                large,
                float(s[take].mean()) if take.any() else None,
                n,
                max_gap,
            )
    return best


def protected_intents(
    gold: Sequence[str],
    small_pred: Sequence[str],
    large_pred: Sequence[str],
    *,
    min_tickets: int = 4,
    margin: float = 0.15,
) -> list[str]:
    """Intents whose tickets the large model gets right clearly more often than the small one
    (by at least `margin`, with at least `min_tickets` examples)."""
    by: dict[str, list[tuple[bool, bool]]] = {}
    for g, s_, l_ in zip(gold, small_pred, large_pred, strict=True):
        by.setdefault(g, []).append((s_ == g, l_ == g))
    out = []
    for intent, xs in by.items():
        if len(xs) < min_tickets:
            continue
        small_acc = sum(a for a, _ in xs) / len(xs)
        large_acc = sum(b for _, b in xs) / len(xs)
        if large_acc - small_acc >= margin:
            out.append(intent)
    return sorted(out)


# --- the router -----------------------------------------------------------------------------


@dataclass
class Router:
    model: str  # the small model's name
    week: int  # trained on weeks 1..week
    temperature: float
    threshold: float
    calib: dict[str, Any] = field(default_factory=dict)  # the held-out slice it was chosen on
    sources: dict[str, Any] = field(default_factory=dict)
    # per-intent guard: a ticket goes to the large model if any of the small model's top
    # `protect_top_k` guesses is a protected intent (one it is clearly weaker at than the large
    # model on dev), since those tickets get lost to a neighbouring intent
    protect: list[str] = field(default_factory=list)
    protect_top_k: int = 2

    def guarded(self, small: SmallModel, p: np.ndarray) -> np.ndarray:
        """True where the guard sends the ticket to the large model."""
        if not self.protect:
            return np.zeros(len(p), bool)
        cols = [small.classes.index(c) for c in self.protect if c in small.classes]
        if not cols:
            return np.zeros(len(p), bool)
        top = np.argsort(-p, axis=1)[:, : self.protect_top_k]
        return np.isin(top, cols).any(axis=1)

    def decide(
        self, small: SmallModel, ticket_ids: Sequence[str], texts: Sequence[str]
    ) -> list[dict[str, Any]]:
        p = apply_temperature(small.probs(ticket_ids, texts), self.temperature)
        idx = p.argmax(axis=1)
        conf = p[np.arange(len(idx)), idx]
        guard = self.guarded(small, p)
        return [
            {
                "ticket_id": t,
                "intent": small.classes[i],
                "confidence": float(c),
                "use_small": bool(c >= self.threshold and not gd),
                "guarded": bool(gd),
            }
            for t, i, c, gd in zip(ticket_ids, idx, conf, guard, strict=True)
        ]

    def save(self, path: Path) -> None:
        if path.exists():
            raise FileExistsError(f"{path} exists; a router is never overwritten")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path) -> Router:
        return cls(**json.loads(path.read_text()))

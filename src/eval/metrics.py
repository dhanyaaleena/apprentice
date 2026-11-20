"""Metric definitions (PLAN.md, "Experiments and metrics"). Pure functions over trace records."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence


def accuracy(gold: Sequence[str], pred: Sequence[str]) -> float:
    if not gold:
        return 0.0
    return sum(g == p for g, p in zip(gold, pred, strict=True)) / len(gold)


def macro_f1(gold: Sequence[str], pred: Sequence[str]) -> float:
    """F1 averaged over the intents in `gold`, so rare intents count as much as common ones."""
    if not gold:
        return 0.0
    tp, fp, fn = Counter(), Counter(), Counter()
    for g, p in zip(gold, pred, strict=True):
        if g == p:
            tp[g] += 1
        else:
            fp[p] += 1
            fn[g] += 1
    scores = []
    for label in set(gold):
        precision = tp[label] / (tp[label] + fp[label]) if tp[label] + fp[label] else 0.0
        recall = tp[label] / (tp[label] + fn[label]) if tp[label] + fn[label] else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / len(scores)


def reliability(scores: Sequence[float], correct: Sequence[bool], bins: int = 10) -> list[dict]:
    """Confidence vs accuracy in equal-width bins: the data behind a reliability diagram."""
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, s in enumerate(scores) if lo <= s < hi or (b == bins - 1 and s == 1.0)]
        if idx:
            out.append(
                {
                    "lo": lo,
                    "hi": hi,
                    "n": len(idx),
                    "confidence": sum(scores[i] for i in idx) / len(idx),
                    "accuracy": sum(bool(correct[i]) for i in idx) / len(idx),
                }
            )
    return out


def expected_calibration_error(
    scores: Sequence[float], correct: Sequence[bool], bins: int = 10
) -> float:
    """ECE: the average gap between confidence and accuracy, weighted by tickets per bin."""
    n = len(scores)
    if not n:
        return 0.0
    return sum(
        r["n"] / n * abs(r["confidence"] - r["accuracy"])
        for r in reliability(scores, correct, bins)
    )


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile, q in [0, 1]."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]

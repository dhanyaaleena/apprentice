"""Score a small model on the weekly eval sample (the same 1,000 tickets as the weekly exam)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from eval.metrics import accuracy, macro_f1


def score(
    gold: Sequence[str],
    pred: Sequence[str],
    conf: np.ndarray,
    *,
    drift: set[str],
    known: set[str],
) -> dict[str, Any]:
    """`known`: the intents the model was trained on. Tickets whose true intent it has never seen
    can't be right; how sure it was on them shows whether routing could catch them."""
    n = len(gold)
    right = [g == p for g, p in zip(gold, pred, strict=True)]
    unseen = [i for i, g in enumerate(gold) if g not in known]
    dr = [i for i, g in enumerate(gold) if g in drift]
    per: dict[str, list[bool]] = defaultdict(list)
    for g, ok in zip(gold, right, strict=True):
        per[g].append(ok)
    return {
        "tickets": n,
        "accuracy": accuracy(gold, pred),
        "macro_f1": macro_f1(gold, pred),
        "mean_confidence": float(conf.mean()) if n else None,
        "drift_tickets": len(dr),
        "drift_accuracy": sum(right[i] for i in dr) / len(dr) if dr else None,
        "unseen_tickets": len(unseen),
        "unseen_mean_confidence": float(conf[unseen].mean()) if unseen else None,
        "unseen_confident": sum(float(conf[i]) >= 0.9 for i in unseen),
        "per_intent": {k: sum(v) / len(v) for k, v in sorted(per.items())},
    }

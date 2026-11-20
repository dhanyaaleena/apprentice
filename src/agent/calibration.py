"""Isotonic calibration: map the model's raw confidence to how often it is actually right.

Fitted on dev tickets (never eval). Pool-adjacent-violators gives a non-decreasing step function
from raw score to accuracy; between fitted points we interpolate linearly. Saved as a small JSON
file per (prompt version, model), since a new prompt or model needs a new calibration.

    make calibrate          # classify dev tickets, fit, save data/calibration/<name>.json
"""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass
from pathlib import Path

CALIBRATION_DIR = Path("data/calibration")


def _pav(xs: list[float], ys: list[float]) -> tuple[list[float], list[float]]:
    """Pool adjacent violators on points sorted by x. Returns block centres and block means.

    Points with the same x are merged first (the model often repeats a score like 0.9), so each
    distinct raw score maps to one calibrated value.
    """
    grouped: dict[float, list[float]] = {}  # x -> [sum_y, count]
    for x, y in zip(xs, ys, strict=True):
        g = grouped.setdefault(x, [0.0, 0])
        g[0] += y
        g[1] += 1
    blocks: list[list[float]] = []  # [sum_x (weighted), sum_y, count]
    for x in sorted(grouped):
        sum_y, count = grouped[x]
        blocks.append([x * count, sum_y, count])
        while len(blocks) > 1 and blocks[-2][1] / blocks[-2][2] > blocks[-1][1] / blocks[-1][2]:
            sx, sy, c = blocks.pop()
            blocks[-1][0] += sx
            blocks[-1][1] += sy
            blocks[-1][2] += c
    return [b[0] / b[2] for b in blocks], [b[1] / b[2] for b in blocks]


@dataclass(frozen=True)
class IsotonicCalibrator:
    xs: tuple[float, ...]  # raw scores, increasing
    ys: tuple[float, ...]  # calibrated scores, non-decreasing
    n_fit: int
    name: str = ""

    @classmethod
    def fit(cls, scores: list[float], correct: list[bool], name: str = "") -> IsotonicCalibrator:
        if len(scores) < 2:
            raise ValueError("need at least two points to calibrate")
        pairs = sorted(zip(scores, (float(c) for c in correct), strict=True))
        xs, ys = _pav([p[0] for p in pairs], [p[1] for p in pairs])
        return cls(tuple(xs), tuple(ys), len(scores), name)

    def __call__(self, score: float) -> float:
        xs, ys = self.xs, self.ys
        if score <= xs[0]:
            return ys[0]
        if score >= xs[-1]:
            return ys[-1]
        i = bisect.bisect_right(xs, score)
        x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
        return y0 + (y1 - y0) * (score - x0) / (x1 - x0) if x1 > x0 else y1

    def save(self, directory: Path = CALIBRATION_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.name}.json"
        path.write_text(
            json.dumps(
                {"name": self.name, "n_fit": self.n_fit, "xs": self.xs, "ys": self.ys}, indent=1
            )
            + "\n"
        )
        return path

    @classmethod
    def load(cls, name: str, directory: Path = CALIBRATION_DIR) -> IsotonicCalibrator:
        d = json.loads((directory / f"{name}.json").read_text())
        return cls(tuple(d["xs"]), tuple(d["ys"]), d["n_fit"], d["name"])


def calibration_name(prompt_version: str, model: str) -> str:
    return f"{prompt_version}--{model}"

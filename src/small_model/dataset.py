"""Weekly training sets for the small model (PLAN.md Core 2, "Training data").

Week n's set holds everything a run has collected from stream weeks 1..n:

- reviewer labels, which always win (a reviewed ticket never gets a model label);
- large-model labels on unreviewed tickets with calibrated confidence >= `min_conf` (0.90):
  distillation, where the big model teaches the small one.

20% of the reviewer labels are held out (`split = "calib"`) to calibrate the small model's
confidence later; which tickets is fixed by a hash of the ticket id, so a ticket never moves
between train and calib from one week to the next. Model labels are never held out: calibration
needs true labels.

Variants: "full" (both sources) and "reviewer_only" (the pseudo-label ablation).

Files are data/train_sets/<run_id>/week{n}[-reviewer-only].parquet, written once. The hash is
over the rows themselves (not the parquet bytes), so a rebuild that gives the same rows is
recognised, and one that gives different rows is refused: a new set is a new version, never an
edit. The true intent is not stored in the files; it is only used to report how accurate the
model labels were. Each set's counts and hash go to the `train_sets` table in runs/calls.db.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from llm.store import DEFAULT_DB

VARIANTS = ("full", "reviewer_only")
COLUMNS = ("ticket_id", "text", "label", "source", "week", "confidence", "split")
SCHEMA = pa.schema(
    [
        ("ticket_id", pa.string()),
        ("text", pa.string()),
        ("label", pa.string()),
        ("source", pa.string()),  # reviewer | model
        ("week", pa.int32()),  # stream week the ticket arrived in
        ("confidence", pa.float64()),  # the large model's calibrated confidence (model labels)
        ("split", pa.string()),  # train | calib
    ]
)


class ChangedTrainingSet(Exception):
    """A rebuild produced different rows for a set that already exists."""


def in_holdout(ticket_id: str, rate: float) -> bool:
    """Stable: the same ticket is always on the same side."""
    h = int(hashlib.sha256(ticket_id.encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < rate


def build_rows(
    traces: Sequence[dict[str, Any]],
    labels: Sequence[dict[str, Any]],
    *,
    variant: str = "full",
    min_conf: float = 0.90,
    holdout_rate: float = 0.20,
) -> list[dict[str, Any]]:
    """`traces`: the run's stream traces for weeks 1..n (with `week`); `labels`: its reviewer
    labels for weeks 1..n. Returns rows sorted by ticket id."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    text = {t["ticket_id"]: t["message"] for t in traces}
    rows = []
    reviewed = set()
    for lab in labels:
        tid = lab["ticket_id"]
        reviewed.add(tid)
        rows.append(
            {
                "ticket_id": tid,
                "text": text[tid],
                "label": lab["reviewer_intent"],
                "source": "reviewer",
                "week": int(lab["week"]),
                "confidence": None,
                "split": "calib" if in_holdout(tid, holdout_rate) else "train",
            }
        )
    if variant == "full":
        for t in traces:
            score = t.get("calibrated_score")
            if t["ticket_id"] in reviewed or t.get("error") or score is None or score < min_conf:
                continue
            if t.get("route") == "small":  # never learn from the small model's own answers
                continue
            rows.append(
                {
                    "ticket_id": t["ticket_id"],
                    "text": t["message"],
                    "label": t["top_intent"],
                    "source": "model",
                    "week": int(t["week"]),
                    "confidence": round(float(score), 6),
                    "split": "train",
                }
            )
    return sorted(rows, key=lambda r: r["ticket_id"])


def rows_hash(rows: Sequence[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps([r[c] for c in COLUMNS], ensure_ascii=False).encode())
        h.update(b"\n")
    return h.hexdigest()


def stats(rows: Sequence[dict[str, Any]], week: int, gold: dict[str, str]) -> dict[str, Any]:
    train = [r for r in rows if r["split"] == "train"]
    model = [r for r in rows if r["source"] == "model"]
    right = [r for r in model if gold.get(r["ticket_id"]) == r["label"]]
    return {
        "rows": len(rows),
        "train": len(train),
        "calib": len(rows) - len(train),
        "reviewer": sum(r["source"] == "reviewer" for r in rows),
        "model": len(model),
        "new_this_week": sum(r["week"] == week for r in rows),
        "intents": len({r["label"] for r in train}),
        "model_label_accuracy": len(right) / len(model) if model else None,
        "model_label_wrong": len(model) - len(right),
    }


def set_path(root: Path, run_id: str, week: int, variant: str) -> Path:
    suffix = "" if variant == "full" else "-" + variant.replace("_", "-")
    return root / "data" / "train_sets" / run_id / f"week{week}{suffix}.parquet"


def write_once(path: Path, rows: Sequence[dict[str, Any]]) -> tuple[str, bool]:
    """Write the set, or confirm an existing file holds exactly these rows. Returns
    (hash, written_now)."""
    digest = rows_hash(rows)
    if path.exists():
        existing = read(path)
        if rows_hash(existing) != digest:
            raise ChangedTrainingSet(
                f"{path} already exists with different rows; training sets are never edited "
                "(build a new run or variant instead)"
            )
        return digest, False
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist([{c: r[c] for c in COLUMNS} for r in rows], schema=SCHEMA)
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)
    return digest, True


def read(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


# --- the record in runs/calls.db --------------------------------------------------------------

DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS train_sets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    run_id TEXT NOT NULL,        -- the run whose labels and traces built it
    week INTEGER NOT NULL,
    variant TEXT NOT NULL,       -- full | reviewer_only
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    min_conf REAL NOT NULL,
    holdout_rate REAL NOT NULL,
    stats_json TEXT NOT NULL,
    UNIQUE (run_id, week, variant)
);
"""


@dataclass
class TrainSet:
    run_id: str
    week: int
    variant: str
    path: str
    sha256: str
    stats: dict[str, Any]
    written: bool = False


class TrainSetStore:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(DB_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def save(self, s: TrainSet, min_conf: float, holdout_rate: float) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO train_sets (ts, run_id, week, variant, path, sha256, "
                "min_conf, holdout_rate, stats_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    time.time(),
                    s.run_id,
                    s.week,
                    s.variant,
                    s.path,
                    s.sha256,
                    min_conf,
                    holdout_rate,
                    json.dumps(s.stats),
                ),
            )

    def sets(self, run_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM train_sets"
        args: tuple = ()
        if run_id:
            sql, args = sql + " WHERE run_id = ?", (run_id,)
        with self._connect() as db:
            out = [dict(r) for r in db.execute(sql + " ORDER BY run_id, variant, week", args)]
        for r in out:
            r["stats"] = json.loads(r.pop("stats_json"))
        return out


def build_week(
    root: Path,
    run_id: str,
    week: int,
    traces: Sequence[dict[str, Any]],
    labels: Sequence[dict[str, Any]],
    *,
    variant: str = "full",
    min_conf: float = 0.90,
    holdout_rate: float = 0.20,
    store: TrainSetStore | None = None,
) -> TrainSet:
    """Build (or confirm) week `week`'s set from traces and labels of weeks 1..week."""
    traces = [t for t in traces if t["week"] <= week]
    labels = [lab for lab in labels if lab["week"] <= week]
    rows = build_rows(traces, labels, variant=variant, min_conf=min_conf, holdout_rate=holdout_rate)
    path = set_path(root, run_id, week, variant)
    digest, written = write_once(path, rows)
    gold = {t["ticket_id"]: t["gold_intent"] for t in traces}
    s = TrainSet(
        run_id, week, variant, str(path.relative_to(root)), digest, stats(rows, week, gold), written
    )
    if store:
        store.save(s, min_conf, holdout_rate)
    return s


def label_counts(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per intent: training rows by source, for the dashboard."""
    by: dict[str, Counter] = {}
    for r in rows:
        if r["split"] == "train":
            by.setdefault(r["label"], Counter())[r["source"]] += 1
    return sorted(
        ({"intent": k, "reviewer": c["reviewer"], "model": c["model"]} for k, c in by.items()),
        key=lambda x: (-(x["reviewer"] + x["model"]), x["intent"]),
    )

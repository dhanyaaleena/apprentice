"""Banking77: download (checksum-pinned) and load.

Source: the official CSVs in PolyAI's task-specific-datasets repo, the same data as the Hugging Face
dataset `PolyAI/banking77` (CC BY 4.0). Ticket IDs are stable: `train-00042` is row 42 of train.csv
(0-based, header excluded), `test-01234` is row 1234 of test.csv.
"""

from __future__ import annotations

import csv
import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

RAW_DIR = Path("data/raw/banking77")
BASE_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"
FILES = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}
EXPECTED_ROWS = {"train": 10003, "test": 3080}
N_INTENTS = 77


@dataclass(frozen=True)
class Ticket:
    id: str
    text: str
    intent: str


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(raw_dir: Path = RAW_DIR) -> None:
    """Fetch any missing file and check every file against its pinned checksum."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, sha in FILES.items():
        path = raw_dir / name
        if not path.exists():
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{BASE_URL}/{name}", tmp)  # noqa: S310 (fixed https URL)
            tmp.replace(path)
        actual = _sha256(path)
        if actual != sha:
            raise ValueError(f"{path}: sha256 {actual} does not match the pinned {sha}")


def load(split: str, raw_dir: Path = RAW_DIR) -> list[Ticket]:
    """All tickets of `train` or `test`, in file order."""
    if split not in EXPECTED_ROWS:
        raise ValueError(f"split must be one of {sorted(EXPECTED_ROWS)}")
    path = raw_dir / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `make data` first")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    tickets = [Ticket(f"{split}-{i:05d}", r["text"], r["category"]) for i, r in enumerate(rows)]
    if len(tickets) != EXPECTED_ROWS[split]:
        raise ValueError(f"{split}: {len(tickets)} rows, expected {EXPECTED_ROWS[split]}")
    return tickets


def load_all(raw_dir: Path = RAW_DIR) -> dict[str, Ticket]:
    return {t.id: t for split in EXPECTED_ROWS for t in load(split, raw_dir)}

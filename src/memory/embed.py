"""Sentence embeddings, free and local: a small model on this machine, cached on disk.

all-MiniLM-L6-v2 (22M parameters, 384 dimensions) embeds 1,000 short messages in about a
second on an M1 CPU. It's a public model downloaded without a login (`token=False`), so a stale
Hugging Face token on the machine can't break it. Vectors are cached in .cache/embeddings.db,
keyed by model and text, so each message is embedded once.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CACHE = Path(".cache/embeddings.db")


class Embedder:
    def __init__(self, model: str = DEFAULT_MODEL, cache: Path | None = CACHE, encoder: Any = None):
        self.model = model
        self.cache = cache
        self._encoder = encoder  # tests pass a fake with .encode(texts) -> array
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(cache) as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS emb (model TEXT, key TEXT, vec BLOB, "
                    "PRIMARY KEY (model, key))"
                )

    @property
    def encoder(self) -> Any:
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.model, device="cpu", token=False)
        return self._encoder

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Unit-length vectors, one row per text (cached ones are not re-embedded)."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        keys = [self._key(t) for t in texts]
        found: dict[str, np.ndarray] = {}
        if self.cache is not None:
            with sqlite3.connect(self.cache) as db:
                for i in range(0, len(keys), 500):
                    chunk = keys[i : i + 500]
                    marks = ",".join("?" * len(chunk))
                    for key, blob in db.execute(
                        f"SELECT key, vec FROM emb WHERE model = ? AND key IN ({marks})",
                        (self.model, *chunk),
                    ):
                        found[key] = np.frombuffer(blob, dtype=np.float32)
        missing = [i for i, k in enumerate(keys) if k not in found]
        if missing:
            new = np.asarray(
                self.encoder.encode(
                    [texts[i] for i in missing], batch_size=64, normalize_embeddings=True
                ),
                dtype=np.float32,
            )
            for i, vec in zip(missing, new, strict=True):
                found[keys[i]] = vec
            if self.cache is not None:
                with sqlite3.connect(self.cache) as db:
                    db.executemany(
                        "INSERT OR REPLACE INTO emb (model, key, vec) VALUES (?, ?, ?)",
                        [(self.model, keys[i], new[j].tobytes()) for j, i in enumerate(missing)],
                    )
        out = np.stack([found[k] for k in keys])
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)

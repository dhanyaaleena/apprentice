"""Versioned memory for the fast loop: corrected examples and learned rules.

PLAN.md: "memory/v{n}.json, never edited in place ... a pointer file names the live version;
`make rollback V=12` moves it back."

Layout, one history per run (arm and seed), so arms never share memory:

    runs/<run_id>/memory/v0.json, v1.json, ...   write-once, read-only, with a content hash
    runs/<run_id>/memory/LIVE                    the version the agent uses now
    runs/<run_id>/memory/pointer_log.jsonl       every move of the pointer, with a reason

A version is created with exclusive-create and made read-only, and its content hash is checked
on every load, so a version can never change after it is written. Rollback only moves the
pointer; nothing is deleted.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FORMAT = 1


def _content_hash(content: dict[str, Any]) -> str:
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True)
class Memory:
    """One version of the agent's memory."""

    version: int
    parent: int | None
    examples: tuple[dict[str, Any], ...] = ()  # {ticket_id, message, intent, wrong_guess, week}
    rules: tuple[dict[str, Any], ...] = ()  # {id, text, intents, from_tickets, week}
    note: str = ""  # why this version exists
    created: float = field(default=0.0, compare=False)

    def content(self) -> dict[str, Any]:
        return {"examples": list(self.examples), "rules": list(self.rules)}

    @property
    def hash(self) -> str:
        return _content_hash(self.content())


class CorruptMemory(RuntimeError):
    """A version file's content no longer matches its recorded hash."""


class MemoryStore:
    def __init__(self, directory: Path | str):
        self.dir = Path(directory)

    @classmethod
    def for_run(cls, run_id: str, root: Path = Path("runs")) -> MemoryStore:
        return cls(root / run_id / "memory")

    # --- paths ----------------------------------------------------------------------------------

    def _path(self, version: int) -> Path:
        return self.dir / f"v{version}.json"

    @property
    def _pointer(self) -> Path:
        return self.dir / "LIVE"

    @property
    def _log(self) -> Path:
        return self.dir / "pointer_log.jsonl"

    # --- versions -------------------------------------------------------------------------------

    def versions(self) -> list[int]:
        if not self.dir.exists():
            return []
        return sorted(int(p.stem[1:]) for p in self.dir.glob("v*.json") if p.stem[1:].isdigit())

    def create(
        self,
        *,
        examples: list[dict[str, Any]] | tuple = (),
        rules: list[dict[str, Any]] | tuple = (),
        parent: int | None = None,
        note: str = "",
    ) -> Memory:
        """Write a new version (never overwriting one). Does not move the pointer."""
        self.dir.mkdir(parents=True, exist_ok=True)
        existing = self.versions()
        version = existing[-1] + 1 if existing else 0
        mem = Memory(version, parent, tuple(examples), tuple(rules), note, time.time())
        record = {
            "format": FORMAT,
            "version": version,
            "parent": parent,
            "created": mem.created,
            "note": note,
            "hash": mem.hash,
            **mem.content(),
        }
        path = self._path(version)
        with path.open("x", encoding="utf-8") as f:  # "x": fails if the file already exists
            json.dump(record, f, indent=1, ensure_ascii=False)
            f.write("\n")
        os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # read-only from now on
        return mem

    def load(self, version: int) -> Memory:
        path = self._path(version)
        if not path.exists():
            raise KeyError(f"memory v{version} does not exist in {self.dir}")
        record = json.loads(path.read_text(encoding="utf-8"))
        mem = Memory(
            record["version"],
            record["parent"],
            tuple(record["examples"]),
            tuple(record["rules"]),
            record.get("note", ""),
            record.get("created", 0.0),
        )
        if mem.hash != record["hash"]:
            raise CorruptMemory(f"memory v{version} was modified after it was written")
        return mem

    # --- the pointer ----------------------------------------------------------------------------

    def live_version(self) -> int | None:
        if not self._pointer.exists():
            return None
        return int(self._pointer.read_text().strip())

    def live(self) -> Memory:
        """The version the agent uses now. A run with no memory yet gets an empty v0."""
        v = self.live_version()
        if v is None:
            self.create(note="empty starting memory")
            self.set_live(0, reason="start")
            v = 0
        return self.load(v)

    def set_live(self, version: int, *, reason: str) -> None:
        """Point the agent at a version (it must exist and be intact). Logged."""
        self.load(version)  # existence and integrity check before moving
        previous = self.live_version()
        tmp = self._pointer.with_suffix(".tmp")
        tmp.write_text(f"{version}\n")
        os.replace(tmp, self._pointer)  # atomic: readers see the old or the new pointer
        with self._log.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps({"ts": time.time(), "from": previous, "to": version, "reason": reason})
                + "\n"
            )

    def rollback(self, version: int, *, reason: str = "manual rollback") -> Memory:
        """Make an earlier version live again. Nothing is deleted or rewritten."""
        self.set_live(version, reason=reason)
        return self.load(version)

    def pointer_log(self) -> list[dict[str, Any]]:
        if not self._log.exists():
            return []
        return [json.loads(line) for line in self._log.read_text().splitlines() if line.strip()]

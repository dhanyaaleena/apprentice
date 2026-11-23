"""Inspect a run's memory and roll it back.

make memory RUN=sim-fast-...                 # versions, live pointer, pointer history
make rollback RUN=sim-fast-... V=12          # make v12 live again
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from memory.store import MemoryStore


def runs_with_memory(root: Path = Path("runs")) -> list[str]:
    return sorted(p.parent.name for p in root.glob("*/memory") if p.is_dir())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["list", "rollback"])
    parser.add_argument("--run", default="")
    parser.add_argument("--version", type=int)
    args = parser.parse_args()

    runs = runs_with_memory()
    if not args.run:
        if len(runs) != 1:
            print(
                "pass RUN=… (runs with memory: " + (", ".join(runs) or "none yet") + ")",
                file=sys.stderr,
            )
            return 1
        args.run = runs[0]
    store = MemoryStore.for_run(args.run)
    if not store.versions():
        print(f"{args.run} has no memory yet", file=sys.stderr)
        return 1

    if args.command == "rollback":
        if args.version is None:
            print("pass V=<version> to roll back to", file=sys.stderr)
            return 1
        before = store.live_version()
        mem = store.rollback(args.version)
        print(
            f"{args.run}: live memory v{before} -> v{mem.version} "
            f"({len(mem.examples)} examples, {len(mem.rules)} rules)"
        )
        return 0

    live = store.live_version()
    print(f"{args.run}: {len(store.versions())} versions, live v{live}")
    for v in store.versions():
        m = store.load(v)
        mark = "*" if v == live else " "
        print(
            f" {mark} v{v:<3} {len(m.examples):4d} examples {len(m.rules):3d} rules  "
            f"{datetime.fromtimestamp(m.created):%Y-%m-%d %H:%M}  {m.note}"
        )
    for e in store.pointer_log()[-10:]:
        print(f"   pointer v{e['from']} -> v{e['to']}: {e['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""A read-only snapshot of the dashboard for static hosting: `make site`, then `make publish`.

Starts the dashboard server on a spare local port, asks it for every view the page opens by
default plus the choices its selectors offer (runs, weeks, versions, the first pages of each list),
and saves each answer as `site/api/<key>.json`. `key` hashes the request path and its non-empty
query parameters (sorted), the same way the page does in snapshot mode, so the page finds each
file by the request it would have sent to the server. Views that weren't saved (searches, deep
pages) say so.

Before anything is written, local paths are rewritten to repo-relative ones and every response is
scanned for API-key shapes; a match stops the export.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import threading
import time
from collections.abc import Callable, Iterable
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit
from urllib.request import urlopen

from ui.runs import MAIN

PAGE = 50  # rows per list page; must match PAGE in index.html
OUTCOMES = ("", "right", "wrong", "error")
SECRET = re.compile(
    r"sk-ant-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{30,}|hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}"
)


def canonical(url: str) -> str:
    """The path plus its non-empty query parameters, sorted by name, unencoded."""
    parts = urlsplit(url)
    params = sorted((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if v != "")
    return parts.path + ("?" + "&".join(f"{k}={v}" for k, v in params) if params else "")


def fnv1a(text: str) -> str:
    """32-bit FNV-1a of the UTF-8 bytes, as 8 hex digits (the page computes the same)."""
    h = 0x811C9DC5
    for b in text.encode():
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return f"{h:08x}"


def key(url: str) -> str:
    return fnv1a(canonical(url))


def q(path: str, **params: object) -> str:
    return path + ("?" + urlencode(params) if params else "")


class SecretFound(RuntimeError):
    pass


def scrub(text: str, root: Path) -> str:
    """Repo-relative paths instead of absolute ones; refuse anything shaped like an API key."""
    text = text.replace(str(root) + "/", "").replace(str(root), ".")
    text = text.replace(str(Path.home()), "~")
    if m := SECRET.search(text):
        raise SecretFound(f"something shaped like an API key ({m.group()[:6]}…)")
    return text


def crawl(get: Callable[[str], object]) -> dict[str, object]:
    """Every request the snapshot answers, mapped to the server's response."""
    out: dict[str, object] = {}

    def fetch(url: str) -> object:
        c = canonical(url)
        if c not in out:
            out[c] = get(url)
        return out[c]

    def ids(rows: Iterable[dict], field: str = "id") -> list[int]:
        return [r[field] for r in rows if isinstance(r.get(field), int)]

    for path in (
        "state",
        "storage",
        "dataset",
        "findings",
        "progress",
        "simulation",
        "policies",
        "demo",
    ):
        fetch(f"/api/{path}")

    # Stored calls: the first pages, and each call shown on them or among the recent ones.
    calls: list[int] = ids(fetch("/api/state")["costs"]["recent"])  # type: ignore[index]
    for offset in range(0, 3 * PAGE, PAGE):
        page = fetch(q("/api/calls", q="", run="", offset=offset, limit=PAGE))
        calls += ids(page["rows"])  # type: ignore[index]

    # Benchmarks: each run in the table.
    for s in fetch(q("/api/results", run=""))["summaries"]:  # type: ignore[index]
        fetch(q("/api/results", run=s["run_id"]))

    # Agent: each run, the first pages of each outcome filter (more for the main runs), and the
    # trace behind every row shown.
    traces: list[int] = []
    for r in fetch(q("/api/agent", run=""))["runs"]:  # type: ignore[index]
        run = r["run_id"]
        fetch(q("/api/agent", run=run))
        pages = 2 if run in MAIN else 1
        for outcome in OUTCOMES:
            for offset in range(0, pages * PAGE, PAGE):
                page = fetch(
                    q(
                        "/api/traces",
                        run=run,
                        outcome=outcome,
                        intent="",
                        q="",
                        offset=offset,
                        limit=PAGE,
                    )
                )
                traces += ids(page["rows"])  # type: ignore[index]
    found = fetch("/api/findings")
    findings = json.dumps(found)
    traces += [int(n) for n in re.findall(r'"\w*trace(?:_id)?": (\d+)', findings)]
    # the three story tickets: their "Open trace" buttons use each ticket's trace id
    traces += [t["id"] for t in found.get("tickets", []) if isinstance(t.get("id"), int)]  # type: ignore[union-attr]

    # Memory: each run; every version for the main runs.
    for run in fetch(q("/api/memory", run=""))["runs"]:  # type: ignore[index]
        d = fetch(q("/api/memory", run=run))
        if run in MAIN:
            for v in d["versions"]:  # type: ignore[index]
                fetch(q("/api/memory", run=run, version=v["version"]))

    # Small model: each run and variant; every week for the main runs.
    first = fetch(q("/api/train_sets", run="", variant="full"))
    for run in first["runs"]:  # type: ignore[index]
        for variant in first["variants"]:  # type: ignore[index]
            d = fetch(q("/api/train_sets", run=run, variant=variant))
            if run in MAIN:
                for w in {x["week"] for x in d["weeks"]}:  # type: ignore[index]
                    fetch(q("/api/train_sets", run=run, variant=variant, week=w))

    # Dataset: the first page of each split, and of each intent in each split (the heat map).
    ds = fetch("/api/dataset")
    for split in ds["splits"]:  # type: ignore[index]
        fetch(q("/api/tickets", split=split["key"], intent="", q="", offset=0, limit=PAGE))
        for intent in ds["intents"]:  # type: ignore[index]
            name = intent if isinstance(intent, str) else intent.get("intent") or intent.get("name")
            fetch(q("/api/tickets", split=split["key"], intent=name, q="", offset=0, limit=PAGE))

    for i in dict.fromkeys(traces):  # each saved ticket, and the model calls behind it
        calls += [c for c in fetch(f"/api/trace/{i}").get("call_ids") or [] if isinstance(c, int)]  # type: ignore[union-attr]
    for i in dict.fromkeys(calls):
        fetch(f"/api/call/{i}")
    return out


def snapshot_page(index: str, meta: dict) -> str:
    """The dashboard page, told it is a snapshot."""
    tag = f"<script>window.APPRENTICE_SNAPSHOT = {json.dumps(meta)};</script>\n"
    return index.replace("<head>", "<head>\n" + tag, 1)


def export(root: Path, out: Path) -> dict:
    from ui import server

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def get(url: str) -> object:
        with urlopen(base + url, timeout=600) as r:  # noqa: S310 (our own local server)
            return json.loads(r.read())

    try:
        answers = crawl(get)
    finally:
        httpd.shutdown()

    files = {
        fnv1a(c): scrub(json.dumps(v, separators=(",", ":")), root) for c, v in answers.items()
    }
    if len(files) != len(answers):
        raise RuntimeError("two requests share a snapshot key")
    if out.exists():
        shutil.rmtree(out)
    (out / "api").mkdir(parents=True)
    for k, text in files.items():
        (out / "api" / f"{k}.json").write_text(text)
    meta = {"taken": time.strftime("%Y-%m-%d"), "views": len(files)}
    page = scrub(snapshot_page(server.INDEX.read_text(), meta), root)
    (out / "index.html").write_text(page)
    (out / ".nojekyll").write_text("")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    return {**meta, "bytes": size}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="site")
    args = ap.parse_args()
    root = Path.cwd()
    info = export(root, root / args.out)
    print(
        f"{info['views']} views, {info['bytes'] / 1e6:.1f} MB in {args.out}/"
        f" (snapshot of {info['taken']})"
    )


if __name__ == "__main__":
    main()

"""Local dashboard: `make ui`, then open http://localhost:8765.

Standard library only. Serves one page and one JSON endpoint (/api/state) that the page polls,
so the numbers update while a run is writing its files. Binds to 127.0.0.1 only.
"""

from __future__ import annotations

import contextlib
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from ui import grade_api, review_api
from ui.agent_view import agent_overview, trace_detail, trace_page
from ui.data import call_detail, dashboard_state, search_calls, storage_info
from ui.dataset import browse_tickets, dataset_overview
from ui.demo_view import demo_model
from ui.findings_view import findings_overview, progress_overview
from ui.memory_view import memory_overview
from ui.policies import policies_overview
from ui.results import results_overview
from ui.simulation import simulation_overview
from ui.small_model_view import train_sets_overview

ROOT = Path.cwd()
INDEX = Path(__file__).with_name("index.html")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 (http.server's naming)
        url = urlsplit(self.path)
        path, qs = url.path, parse_qs(url.query)

        def arg(name: str, default: str = "") -> str:
            return qs.get(name, [default])[0]

        if path == "/":
            self._send(200, "text/html; charset=utf-8", INDEX.read_bytes())
        elif path == "/api/state":
            self._json(dashboard_state(ROOT))
        elif path == "/api/storage":
            self._json(storage_info(ROOT))
        elif path == "/api/dataset":
            self._json(dataset_overview(ROOT))
        elif path == "/api/tickets":
            offset, limit = arg("offset", "0"), arg("limit", "50")
            if not (offset.isdigit() and limit.isdigit()):
                self._send(400, "application/json", b'{"error": "offset and limit are numbers"}')
                return
            try:
                result = browse_tickets(
                    ROOT,
                    split=arg("split", "week1"),
                    intent=arg("intent"),
                    query=arg("q"),
                    offset=int(offset),
                    limit=int(limit),
                )
            except ValueError as e:
                self._send(400, "application/json", json.dumps({"error": str(e)}).encode())
                return
            self._json(result)
        elif path == "/api/calls":
            offset, limit = arg("offset", "0"), arg("limit", "50")
            if not (offset.isdigit() and limit.isdigit()):
                self._send(400, "application/json", b'{"error": "offset and limit are numbers"}')
                return
            self._json(
                search_calls(
                    ROOT / "runs" / "calls.db",
                    query=arg("q"),
                    run_id=arg("run"),
                    offset=int(offset),
                    limit=int(limit),
                )
            )
        elif path == "/api/memory":
            v = arg("version")
            self._json(memory_overview(ROOT, arg("run"), int(v) if v.isdigit() else None))
        elif path == "/api/train_sets":
            w = arg("week")
            self._json(
                train_sets_overview(
                    ROOT, arg("run"), int(w) if w.isdigit() else None, arg("variant") or "full"
                )
            )
        elif path == "/api/findings":
            self._json(findings_overview(ROOT))
        elif path == "/api/progress":
            self._json(progress_overview(ROOT))
        elif path == "/api/simulation":
            self._json(simulation_overview(ROOT))
        elif path == "/api/results":
            self._json(results_overview(ROOT, arg("run")))
        elif path == "/api/agent":
            self._json(agent_overview(ROOT, arg("run")))
        elif path == "/api/traces":
            offset, limit = arg("offset", "0"), arg("limit", "50")
            if not (offset.isdigit() and limit.isdigit()):
                self._send(400, "application/json", b'{"error": "offset and limit are numbers"}')
                return
            outcome = arg("outcome")
            if outcome not in ("", "right", "wrong", "error"):
                self._send(
                    400, "application/json", b'{"error": "outcome is right, wrong or error"}'
                )
                return
            self._json(
                trace_page(
                    ROOT,
                    arg("run"),
                    outcome=outcome,
                    intent=arg("intent"),
                    query=arg("q"),
                    offset=int(offset),
                    limit=int(limit),
                )
            )
        elif path.startswith("/api/trace/") and path.removeprefix("/api/trace/").isdigit():
            detail = trace_detail(ROOT, int(path.removeprefix("/api/trace/")))
            if detail is None:
                self._send(404, "application/json", b'{"error": "no such trace"}')
            else:
                self._json(detail)
        elif path == "/api/demo":
            self._json(demo_model(ROOT, arg("run")))
        elif path == "/api/policies":
            self._json(policies_overview(ROOT))
        elif path == "/api/grading":
            self._reply(*grade_api.grading_state(ROOT, arg("run"), arg("ticket")))
        elif path.startswith("/api/review/") and path.removeprefix("/api/review/").isdigit():
            self._reply(*review_api.get_item(ROOT, int(path.removeprefix("/api/review/"))))
        elif path == "/api/review":
            self._reply(*review_api.get_state(ROOT))
        elif path == "/api/intents":
            self._reply(*review_api.get_intents(ROOT))
        elif path.startswith("/api/call/") and path.removeprefix("/api/call/").isdigit():
            detail = call_detail(ROOT / "runs" / "calls.db", int(path.removeprefix("/api/call/")))
            if detail is None:
                self._send(404, "application/json", b'{"error": "no such call"}')
            else:
                self._send(200, "application/json", json.dumps(detail).encode())
        else:
            self._send(404, "text/plain", b"not found")

    def do_POST(self) -> None:  # noqa: N802 (http.server's naming)
        # Writes need a custom header and a JSON body. A browser won't send a custom header to
        # this server from another site without a CORS preflight, which this server never allows,
        # so only the dashboard page itself can write.
        if self.headers.get("X-Dashboard") != "1" or not (
            self.headers.get("Content-Type", "").startswith("application/json")
        ):
            self._send(403, "application/json", b'{"error": "writes only from the dashboard"}')
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > 100_000:
            self._send(413, "application/json", b'{"error": "body too large"}')
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(400, "application/json", b'{"error": "body is not JSON"}')
            return
        if not isinstance(body, dict):
            self._send(400, "application/json", b'{"error": "body must be a JSON object"}')
            return

        parts = urlsplit(self.path).path.strip("/").split("/")
        if parts == ["api", "grading"]:
            self._reply(*grade_api.submit_grade(ROOT, body))
        elif parts == ["api", "review", "practice"]:
            self._reply(*review_api.post_practice(ROOT, body))
        elif len(parts) == 3 and parts[:2] == ["api", "review"] and parts[2].isdigit():
            self._reply(*review_api.post_submit(ROOT, int(parts[2]), body))
        elif (
            len(parts) == 4
            and parts[:2] == ["api", "review"]
            and parts[2].isdigit()
            and parts[3] == "skip"
        ):
            self._reply(*review_api.post_skip(ROOT, int(parts[2])))
        else:
            self._send(404, "application/json", b'{"error": "not found"}')

    def _reply(self, status: int, data: object) -> None:
        self._send(status, "application/json", json.dumps(data).encode())

    def _json(self, data: object) -> None:
        self._send(200, "application/json", json.dumps(data).encode())

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:  # keep the terminal quiet while polling
        pass


def main() -> None:
    port = int(os.environ.get("UI_PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Dashboard: http://localhost:{port}  (Ctrl+C to stop)")
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()


if __name__ == "__main__":
    main()

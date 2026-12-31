"""Local HTTP server (stdlib only): static viewer, JSON snapshot and an SSE stream."""

import json
import queue
import threading
from http.server import (
    BaseHTTPRequestHandler,
    ThreadingHTTPServer,
)
from pathlib import Path
from typing import Any
from urllib.parse import (
    parse_qs,
    urlsplit,
)

from langdraw._store import Store

STATIC_DIR = Path(__file__).parent / "static"
KEEPALIVE_SECONDS = 15


def _make_handler(store: Store) -> type[BaseHTTPRequestHandler]:
    """Build a request handler class bound to `store`."""

    class Handler(BaseHTTPRequestHandler):
        """Serves the viewer page, the state snapshot and live events."""

        def log_message(self, format: str, *args: Any) -> None:
            """Keep the user's console clean."""

        def do_GET(self) -> None:
            """Route GET requests."""
            url = urlsplit(self.path)
            path = url.path
            if path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", (STATIC_DIR / "index.html").read_bytes())
            elif path == "/api/state":
                body = json.dumps(store.snapshot(), ensure_ascii=False).encode()
                self._send(200, "application/json; charset=utf-8", body)
            elif path == "/api/export":
                snapshot = store.snapshot(include_full=True)
                body = json.dumps({"schema_version": "0.1", **snapshot}, ensure_ascii=False, indent=2).encode()
                self._send(200, "application/json; charset=utf-8", body, download="langdraw-export.json")
            elif path == "/api/full":
                self._send_full(parse_qs(url.query))
            elif path == "/events":
                self._stream_events()
            else:
                self._send(404, "text/plain; charset=utf-8", b"not found")

        def _send(self, status: int, content_type: str, body: bytes, download: str | None = None) -> None:
            """Send a complete response with no-store caching, optionally as a file download."""
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.end_headers()
            self.wfile.write(body)

        def _send_full(self, query: dict[str, list[str]]) -> None:
            """Send the full text of one shortened input or output, as plain text."""
            run_id = query.get("run", [""])[0]
            seq = query.get("seq", [""])[0]
            text = store.get_full(run_id, int(seq)) if seq.isdigit() else None
            if text is None:
                self._send(404, "text/plain; charset=utf-8", b"not kept: the run may have been dropped")
            else:
                self._send(200, "text/plain; charset=utf-8", text.encode())

        def _write_sse(self, message: dict[str, Any]) -> None:
            """Write one Server-Sent Events message and flush it immediately."""
            data = json.dumps(message, ensure_ascii=False)
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()

        def _stream_events(self) -> None:
            """Stream the snapshot, then live store updates, until the client disconnects."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            q, snapshot = store.subscribe()
            try:
                self._write_sse({"kind": "snapshot", "data": snapshot})
                while True:
                    try:
                        message = q.get(timeout=KEEPALIVE_SECONDS)
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        continue
                    self._write_sse(message)
            except OSError:
                # Browser tab closed (BrokenPipe / ConnectionReset / ConnectionAborted).
                pass
            finally:
                store.unsubscribe(q)

    return Handler


def serve(store: Store, host: str, port: int) -> ThreadingHTTPServer:
    """Bind the server and run it on a daemon thread. Raises OSError if the port is taken."""
    server = ThreadingHTTPServer((host, port), _make_handler(store))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, name="langdraw-server", daemon=True)
    thread.start()
    return server

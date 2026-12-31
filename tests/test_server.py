"""Local HTTP server: viewer page, JSON endpoints and the SSE stream."""

import json
import urllib.request

from conftest import STORE, build_react

from langdraw._server import serve


def get(url: str) -> tuple[int, str, bytes]:
    """GET `url` and return (status, content type, body)."""
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.status, response.headers["Content-Type"], response.read()


def test_server_serves_viewer_state_and_export(human):
    """The viewer page, state snapshot and export endpoints respond with the expected content."""
    server = serve(STORE, "127.0.0.1", 0)  # port 0 = any free port
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        build_react("served").invoke(human)

        status, content_type, body = get(base + "/")
        assert status == 200 and content_type.startswith("text/html")
        assert b"<title>langdraw</title>" in body

        status, _, body = get(base + "/api/state")
        state = json.loads(body)
        assert any(r["graph_name"] == "served" for r in state["runs"])

        status, _, body = get(base + "/api/export")
        assert json.loads(body)["schema_version"]
    finally:
        server.shutdown()


def test_sse_stream_starts_with_snapshot():
    """A new SSE subscriber first receives the full snapshot."""
    server = serve(STORE, "127.0.0.1", 0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/events", timeout=5) as response:
            assert response.headers["Content-Type"].startswith("text/event-stream")
            first = response.readline()
        assert first.startswith(b"data: ")
        assert json.loads(first[len(b"data: ") :])["kind"] == "snapshot"
    finally:
        server.shutdown()

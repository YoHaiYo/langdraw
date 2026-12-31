"""Local HTTP server: viewer page, JSON endpoints and the SSE stream."""

import json
import urllib.error
import urllib.request

from conftest import STORE, build_react
from langchain_core.messages import HumanMessage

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


def test_long_preview_keeps_head_and_tail_and_serves_full_text():
    """A long state is previewed as head + tail, and /api/full and the export return all of it."""
    server = serve(STORE, "127.0.0.1", 0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        first, last = "FIRST-" + "a" * 3000, "LAST-" + "z" * 3000
        build_react("long_state").invoke({"messages": [HumanMessage(content=first), HumanMessage(content=last)]})
        run = [r for r in STORE.snapshot()["runs"] if r["graph_name"] == "long_state"][-1]
        start = next(e for e in run["events"] if e["type"] == "run_start")

        assert start["truncated"] is True
        assert "FIRST-" in start["input"] and start["input"].rstrip().endswith("}")
        assert "characters hidden" in start["input"] and len(start["input"]) < 2200

        _, content_type, body = get(f"{base}/api/full?run={run['run_id']}&seq={start['seq']}")
        assert content_type.startswith("text/plain")
        assert first in body.decode() and last in body.decode()

        _, _, body = get(base + "/api/export")
        exported = next(r for r in json.loads(body)["runs"] if r["run_id"] == run["run_id"])
        assert last in next(e for e in exported["events"] if e["seq"] == start["seq"])["full"]
    finally:
        server.shutdown()


def test_full_text_of_unknown_event_is_404():
    """Asking for a full text the server does not keep returns 404."""
    server = serve(STORE, "127.0.0.1", 0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        try:
            urllib.request.urlopen(f"{base}/api/full?run=nope&seq=1", timeout=5)
            raise AssertionError("expected 404")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404
    finally:
        server.shutdown()

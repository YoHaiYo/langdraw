"""langdraw: watch your LangGraph flow live in a browser tab (local only, prototype).

Usage:
    import langdraw
    langdraw.start()   # then open http://127.0.0.1:7777 and run your graph as usual
"""

import os
import sys
import webbrowser
from importlib.metadata import version

from langdraw._patch import install
from langdraw._server import serve
from langdraw._store import Store

__all__ = ["start"]
__version__ = version("langdraw")  # single source of truth: pyproject.toml

_url: str | None = None


def start(
    port: int = 7777,
    host: str = "127.0.0.1",
    open_browser: bool = False,
    max_runs: int = 30,
) -> str | None:
    """Start the local viewer and begin observing every LangGraph run in this process.

    Safe to call more than once. Never raises: if the viewer cannot start, the
    app keeps running unobserved.

    Args:
        port: Port for the viewer. Default 7777.
        host: Bind address. Keep 127.0.0.1 unless you know you need otherwise.
        open_browser: Open the viewer in the default browser.
        max_runs: How many recent runs to keep in memory.

    Returns:
        The viewer URL, or None if langdraw is disabled or could not start.
    """
    global _url
    if os.environ.get("LANGDRAW_DISABLE") == "1":
        return None
    if _url is not None:
        return _url

    store = Store(max_runs=max_runs)
    try:
        serve(store, host, port)
    except OSError as exc:
        print(f"langdraw: could not bind {host}:{port} ({exc}); viewer disabled", file=sys.stderr)
        return None
    install(store)

    _url = f"http://{host}:{port}"
    print(f"langdraw: viewer running at {_url}", file=sys.stderr)
    if open_browser:
        webbrowser.open(_url)
    return _url

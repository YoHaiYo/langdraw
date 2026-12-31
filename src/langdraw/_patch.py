"""Patches Pregel.stream / Pregel.astream so every compiled graph run is observed.

`invoke` calls `stream` and `ainvoke` calls `astream` internally, so wrapping
these two covers all four entry points without injecting the handler twice.
Graphs are registered on their first run, which also catches graphs compiled
before `langdraw.start()` was called.
"""

import functools
import hashlib
import json
import warnings
import weakref
from collections.abc import (
    AsyncIterator,
    Iterator,
)
from typing import Any

from langchain_core.callbacks import BaseCallbackManager
from langchain_core.runnables.config import (
    RunnableConfig,
    ensure_config,
)
from langgraph.pregel import Pregel

from langdraw._handler import LangdrawHandler
from langdraw._store import Store

_installed = False
_graph_ids: "weakref.WeakKeyDictionary[Pregel, tuple[str, str]]" = weakref.WeakKeyDictionary()


def _describe(graph: Pregel) -> dict[str, Any]:
    """Extract nodes, edges and tool lists from a compiled graph."""
    drawable = graph.get_graph()
    nodes = []
    for node in drawable.nodes.values():
        if node.id == "__start__":
            kind = "start"
        elif node.id == "__end__":
            kind = "end"
        else:
            kind = "node"
        entry: dict[str, Any] = {"id": node.id, "name": node.name, "type": kind}
        tools_by_name = getattr(node.data, "tools_by_name", None)
        if isinstance(tools_by_name, dict):
            entry["type"] = "tool_node"
            entry["tools"] = sorted(tools_by_name)
        nodes.append(entry)
    edges = [
        {
            "source": edge.source,
            "target": edge.target,
            "conditional": bool(edge.conditional),
            "label": None if edge.data is None else str(edge.data),
        }
        for edge in drawable.edges
    ]
    name = graph.name or "LangGraph"
    structure = json.dumps({"name": name, "nodes": nodes, "edges": edges}, sort_keys=True)
    graph_id = "g_" + hashlib.sha1(structure.encode()).hexdigest()[:8]
    return {"graph_id": graph_id, "name": name, "nodes": nodes, "edges": edges}


def _register(graph: Pregel, store: Store) -> tuple[str, str]:
    """Register the graph's structure once per graph object; return (graph_id, name)."""
    try:
        cached = _graph_ids.get(graph)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    described = _describe(graph)
    store.add_graph(described)
    result = (described["graph_id"], described["name"])
    try:
        _graph_ids[graph] = result
    except TypeError:
        pass
    return result


def _has_handler(callbacks: Any) -> bool:
    """Return whether `callbacks` (a list or a callback manager) already holds a LangdrawHandler."""
    if isinstance(callbacks, list):
        return any(isinstance(h, LangdrawHandler) for h in callbacks)
    if isinstance(callbacks, BaseCallbackManager):
        return any(isinstance(h, LangdrawHandler) for h in callbacks.handlers)
    return False


def _with_handler(callbacks: Any, handler: LangdrawHandler) -> Any:
    """Return `callbacks` with `handler` added, without mutating the caller's objects."""
    if callbacks is None:
        return [handler]
    if isinstance(callbacks, list):
        return [*callbacks, handler]
    if isinstance(callbacks, BaseCallbackManager):
        manager = callbacks.copy()
        manager.add_handler(handler, inherit=True)
        return manager
    return callbacks


def _prepare(graph: Pregel, config: RunnableConfig | None, store: Store) -> RunnableConfig | None:
    """Return a config with a fresh LangdrawHandler, unless this is a nested (sub)graph call."""
    try:
        callbacks = ensure_config(config).get("callbacks")
        if _has_handler(callbacks):
            # Subgraph or nested call: the parent run's handler is already inherited.
            return config
        graph_id, name = _register(graph, store)
        handler = LangdrawHandler(store, graph_id, name)
        return {**(config or {}), "callbacks": _with_handler(callbacks, handler)}
    except Exception as exc:
        warnings.warn(f"langdraw: could not observe graph run ({exc!r}); running it unobserved", stacklevel=3)
        return config


def install(store: Store) -> None:
    """Wrap Pregel.stream and Pregel.astream (idempotent)."""
    global _installed
    if _installed:
        return
    original_stream = Pregel.stream
    original_astream = Pregel.astream

    @functools.wraps(original_stream)
    def stream(self: Pregel, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Iterator[Any]:
        """Patched `Pregel.stream`: observe the run, then delegate to the original."""
        yield from original_stream(self, input, _prepare(self, config, store), **kwargs)

    @functools.wraps(original_astream)
    async def astream(
        self: Pregel, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        """Patched `Pregel.astream`: observe the run, then delegate to the original."""
        async for chunk in original_astream(self, input, _prepare(self, config, store), **kwargs):
            yield chunk

    Pregel.stream = stream  # type: ignore[method-assign]
    Pregel.astream = astream  # type: ignore[method-assign]
    _installed = True

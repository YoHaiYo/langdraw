"""LangChain callback handler that turns one graph run into langdraw events."""

import functools
import json
import time
import uuid
import warnings
from collections.abc import Callable
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ToolMessage,
)
from langchain_core.outputs import LLMResult
from langgraph.errors import (
    GraphBubbleUp,
    GraphInterrupt,
)
from langgraph.types import Command
from pydantic import BaseModel

from langdraw._store import Store

PREVIEW_HEAD = 500  # characters kept from the start of a long preview
PREVIEW_TAIL = 1500  # characters kept from the end: the newest messages live there
FULL_LIMIT = 100_000  # longest full text kept on the server for "Show all"
LIST_HEAD = 10  # items kept from the start of a long list
LIST_TAIL = 40  # items kept from the end of a long list
ERROR_LIMIT = 2000  # characters kept from an error message


def _jsonable(obj: Any, depth: int = 0) -> Any:
    """Convert an arbitrary object into something json.dumps can handle."""
    if depth > 8:
        return repr(obj)[:200]
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, BaseMessage):
        data: dict[str, Any] = {"type": obj.type, "content": obj.content}
        if isinstance(obj, AIMessage) and obj.tool_calls:
            data["tool_calls"] = [{"name": c["name"], "args": c["args"]} for c in obj.tool_calls]
        if isinstance(obj, ToolMessage):
            data["name"] = obj.name
        return _jsonable(data, depth + 1)
    if isinstance(obj, Command):
        data = {"goto": obj.goto, "update": obj.update, "resume": obj.resume}
        return _jsonable({k: v for k, v in data.items() if v not in (None, (), [])}, depth + 1)
    if isinstance(obj, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in list(obj.items())[:50]}
    if isinstance(obj, (list, tuple, set)):
        items = list(obj)
        if len(items) > LIST_HEAD + LIST_TAIL:
            hidden = f"... {len(items) - LIST_HEAD - LIST_TAIL} items hidden ..."
            items = [*items[:LIST_HEAD], hidden, *items[-LIST_TAIL:]]
        return [_jsonable(v, depth + 1) for v in items]
    if isinstance(obj, BaseModel):
        try:
            return _jsonable(obj.model_dump(), depth + 1)
        except Exception:
            return repr(obj)
    return repr(obj)


def _cut(text: str, head: int, tail: int) -> str:
    """Keep the start and the end of `text`, replacing the middle with a marker.

    Args:
        text: The text to shorten.
        head: Number of characters to keep from the start.
        tail: Number of characters to keep from the end.

    Returns:
        `text` unchanged if it is short enough, otherwise its head, a marker and its tail.
    """
    if len(text) <= head + tail:
        return text
    hidden = len(text) - head - tail
    return f"{text[:head]}\n\n... {hidden:,} characters hidden ...\n\n{text[-tail:]}"


def _preview(obj: Any) -> tuple[str, str | None]:
    """Serialize `obj` as JSON and shorten it for display.

    Long text keeps its start and its end, because the newest messages of a
    state are at the end.

    Args:
        obj: Any input or output captured from the graph.

    Returns:
        The preview, and the full text (itself capped at FULL_LIMIT) when the
        preview is shortened, otherwise None.
    """
    try:
        text = json.dumps(_jsonable(obj), ensure_ascii=False, indent=2, default=repr)
    except Exception:
        text = repr(obj)
    preview = _cut(text, PREVIEW_HEAD, PREVIEW_TAIL)
    if preview == text:
        return text, None
    return preview, _cut(text, FULL_LIMIT // 5, FULL_LIMIT - FULL_LIMIT // 5)


def _guarded(method: Callable[..., None]) -> Callable[..., None]:
    """Never let a langdraw bug break the user's graph run."""

    @functools.wraps(method)
    def wrapper(self: "LangdrawHandler", *args: Any, **kwargs: Any) -> None:
        """Call the wrapped callback, downgrading any exception to a one-time warning."""
        try:
            method(self, *args, **kwargs)
        except Exception as exc:
            if not self._warned:
                self._warned = True
                warnings.warn(f"langdraw: event capture failed ({exc!r}); continuing without it", stacklevel=2)

    return wrapper


class LangdrawHandler(BaseCallbackHandler):
    """Collects the events of a single top-level graph run.

    A new handler is created for every top-level invoke/stream call, so the
    first chain it sees is always the graph itself.
    """

    run_inline = True
    raise_error = False

    def __init__(self, store: Store, graph_id: str, graph_name: str) -> None:
        """Create a handler that records into `store` for the given graph."""
        self._store = store
        self._graph_id = graph_id
        self._graph_name = graph_name
        self._run: dict[str, Any] | None = None
        self._root_id: UUID | None = None
        self._t0 = 0.0
        self._nodes: dict[UUID, str] = {}
        self._starts: dict[UUID, float] = {}
        self._llm_nodes: dict[UUID, str | None] = {}
        self._tool_names: dict[UUID, tuple[str | None, str]] = {}
        self._interrupted = False
        self._warned = False

    # ---- helpers ------------------------------------------------------

    def _emit(self, event_type: str, full: str | None = None, **fields: Any) -> None:
        """Stamp an event with run id, timestamps and sequence, and record it in the store.

        Args:
            event_type: The event type, such as "node_start".
            full: The full text behind a shortened input or output, if any.
            **fields: Event fields; None values are dropped.
        """
        if self._run is None:
            return
        now = time.time()
        event = {
            "type": event_type,
            "run_id": self._run["run_id"],
            "graph_id": self._graph_id,
            "ts": round(now * 1000),
            "t_ms": round((now - self._t0) * 1000),
            **{k: v for k, v in fields.items() if v is not None},
        }
        if full is not None:
            event["truncated"] = True
        self._store.add_event(self._run, event, full=full)

    def _elapsed(self, run_id: UUID) -> int | None:
        """Pop the start time of `run_id` and return the elapsed milliseconds, if known."""
        started = self._starts.pop(run_id, None)
        return None if started is None else round((time.time() - started) * 1000)

    @staticmethod
    def _node_of(metadata: dict[str, Any] | None) -> str | None:
        """Return the LangGraph node name stored in callback metadata, if any."""
        return (metadata or {}).get("langgraph_node")

    # ---- chains: the graph run and its nodes ---------------------------

    @_guarded
    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Record the run start, or a node start for direct children of the graph run."""
        if self._root_id is None:
            self._root_id = run_id
            self._t0 = time.time()
            self._run = {
                "run_id": f"r_{uuid.uuid4().hex[:10]}",
                "graph_id": self._graph_id,
                "graph_name": self._graph_name,
                "started_at": round(self._t0 * 1000),
                "status": "running",
                "duration_ms": None,
                "events": [],
            }
            self._store.add_run(self._run)
            text, full = _preview(inputs)
            self._emit("run_start", input=text, full=full)
            return

        name = kwargs.get("name")
        node = self._node_of(metadata)
        if parent_run_id != self._root_id or node is None or name != node:
            return
        self._nodes[run_id] = node
        self._starts[run_id] = time.time()
        text, full = _preview(inputs)
        self._emit(
            "node_start",
            node=node,
            step=(metadata or {}).get("langgraph_step"),
            input=text,
            full=full,
        )

    @_guarded
    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        """Record a node end or the run end."""
        if run_id == self._root_id:
            text, full = _preview(outputs)
            status = "interrupted" if self._interrupted else "success"
            self._emit("run_end", status=status, output=text, full=full)
            return
        node = self._nodes.pop(run_id, None)
        if node is None:
            return
        text, full = _preview(outputs)
        self._emit("node_end", node=node, duration_ms=self._elapsed(run_id), output=text, full=full)

    @_guarded
    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        """Record node errors, keeping interrupts and Command bubbling apart from real errors."""
        interrupted = isinstance(error, GraphInterrupt)
        bubbling = isinstance(error, GraphBubbleUp) and not interrupted
        if interrupted:
            self._interrupted = True

        if run_id == self._root_id:
            if interrupted:
                status = "interrupted"
            elif bubbling:
                status = "success"
            else:
                status = "error"
            self._emit("run_end", status=status, error=None if bubbling or interrupted else repr(error))
            return

        node = self._nodes.pop(run_id, None)
        if node is None:
            return
        duration = self._elapsed(run_id)
        if interrupted:
            self._emit("node_interrupt", node=node, duration_ms=duration, output=repr(error)[:ERROR_LIMIT])
        elif bubbling:
            self._emit("node_end", node=node, duration_ms=duration, output=repr(error)[:ERROR_LIMIT])
        else:
            self._emit("node_error", node=node, duration_ms=duration, error=repr(error)[:ERROR_LIMIT])

    # ---- LLM calls -----------------------------------------------------

    def _llm_start(
        self,
        serialized: dict[str, Any] | None,
        prompt: Any,
        run_id: UUID,
        metadata: dict[str, Any] | None,
        kwargs: dict[str, Any],
    ) -> None:
        """Shared body of `on_chat_model_start` and `on_llm_start`."""
        serialized = serialized or {}
        model = (
            (metadata or {}).get("ls_model_name")
            or kwargs.get("name")
            or serialized.get("name")
            or (serialized.get("id") or ["llm"])[-1]
        )
        node = self._node_of(metadata)
        self._llm_nodes[run_id] = node
        self._starts[run_id] = time.time()
        text, full = _preview(prompt)
        self._emit("llm_start", node=node, model=str(model), input=text, full=full)

    @_guarded
    def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None,
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Record a chat model call (only the last prompt message is previewed)."""
        last = messages[0][-1] if messages and messages[0] else None
        self._llm_start(serialized, last, run_id, metadata, kwargs)

    @_guarded
    def on_llm_start(
        self,
        serialized: dict[str, Any] | None,
        prompts: list[str],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Record a completion-style LLM call."""
        self._llm_start(serialized, prompts[-1] if prompts else None, run_id, metadata, kwargs)

    @_guarded
    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        """Record an LLM result with token usage when the provider reports it."""
        node = self._llm_nodes.pop(run_id, None)
        tokens = None
        output: Any = None
        generation = response.generations[0][0] if response.generations and response.generations[0] else None
        if generation is not None:
            message = getattr(generation, "message", None)
            output = message if message is not None else generation.text
            usage = getattr(message, "usage_metadata", None)
            if usage:
                tokens = {"input": usage.get("input_tokens"), "output": usage.get("output_tokens")}
        text, full = _preview(output)
        self._emit(
            "llm_end",
            node=node,
            duration_ms=self._elapsed(run_id),
            tokens=tokens,
            output=text,
            full=full,
        )

    @_guarded
    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        """Record a failed LLM call."""
        node = self._llm_nodes.pop(run_id, None)
        self._emit("llm_error", node=node, duration_ms=self._elapsed(run_id), error=repr(error)[:ERROR_LIMIT])

    # ---- tools ---------------------------------------------------------

    @_guarded
    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Record a tool call."""
        tool = str(kwargs.get("name") or (serialized or {}).get("name") or "tool")
        node = self._node_of(metadata)
        self._tool_names[run_id] = (node, tool)
        self._starts[run_id] = time.time()
        text, full = _preview(inputs if inputs is not None else input_str)
        self._emit("tool_start", node=node, tool=tool, input=text, full=full)

    @_guarded
    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        """Record a tool result."""
        node, tool = self._tool_names.pop(run_id, (None, "tool"))
        text, full = _preview(output)
        self._emit(
            "tool_end",
            node=node,
            tool=tool,
            duration_ms=self._elapsed(run_id),
            output=text,
            full=full,
        )

    @_guarded
    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        """Record a failed tool call."""
        node, tool = self._tool_names.pop(run_id, (None, "tool"))
        duration = self._elapsed(run_id)
        if isinstance(error, GraphInterrupt):
            # e.g. a human-in-the-loop tool calling interrupt(): waiting, not failing.
            self._emit("tool_interrupt", node=node, tool=tool, duration_ms=duration, output=repr(error)[:ERROR_LIMIT])
            return
        self._emit("tool_error", node=node, tool=tool, duration_ms=duration, error=repr(error)[:ERROR_LIMIT])

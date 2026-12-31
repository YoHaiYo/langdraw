"""Shared fixtures and small graphs used across the test suite."""

from typing import Annotated, TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from langdraw._patch import install
from langdraw._store import Store

# install() patches Pregel once per process, so the whole test session shares one store.
STORE = Store(max_runs=1000)
install(STORE)


class MsgState(TypedDict):
    """State holding a message list, for the ReAct-style graph."""

    messages: Annotated[list[AnyMessage], add_messages]


class XState(TypedDict):
    """Minimal single-string state, for the error and interrupt graphs."""

    x: str


@tool
def lookup(query: str) -> str:
    """Fake lookup tool."""
    return f"found {query}"


def build_react(name: str):
    """Build agent -> tools -> agent -> END, with one fake LLM call per agent visit."""
    llm = FakeListChatModel(responses=["thinking"])

    def agent(state: MsgState) -> dict:
        """Call the fake LLM, then request the lookup tool once before finishing."""
        llm.invoke(state["messages"])
        already_used_tool = any(isinstance(m, ToolMessage) for m in state["messages"])
        if already_used_tool:
            return {"messages": [AIMessage(content="done")]}
        call = {"name": "lookup", "args": {"query": "q"}, "id": "call_1"}
        return {"messages": [AIMessage(content="", tool_calls=[call])]}

    def tools(state: MsgState) -> dict:
        """Run the requested lookup tool call."""
        call = state["messages"][-1].tool_calls[0]
        result = lookup.invoke(call["args"])
        return {"messages": [ToolMessage(content=result, tool_call_id=call["id"])]}

    def route(state: MsgState) -> str:
        """Route to the tools node while the last message requests a tool."""
        return "tools" if state["messages"][-1].tool_calls else END

    builder = StateGraph(MsgState)
    builder.add_node("agent", agent)
    builder.add_node("tools", tools)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route, ["tools", END])
    builder.add_edge("tools", "agent")
    return builder.compile(name=name)


def build_failing(name: str):
    """Build a one-node graph whose node always raises."""

    def boom(state: XState) -> dict:
        """Always raise, to exercise error capture."""
        raise RuntimeError("kaboom")

    builder = StateGraph(XState)
    builder.add_node("boom", boom)
    builder.add_edge(START, "boom")
    builder.add_edge("boom", END)
    return builder.compile(name=name)


def build_hitl(name: str):
    """Build ask (interrupts) -> child (a compiled subgraph used as a node)."""
    sub_builder = StateGraph(XState)
    sub_builder.add_node("inner", lambda s: {"x": s["x"] + "!"})
    sub_builder.add_edge(START, "inner")
    subgraph = sub_builder.compile(name=f"{name}_sub")

    builder = StateGraph(XState)
    builder.add_node("ask", lambda s: {"x": interrupt("need a human")})
    builder.add_node("child", subgraph)
    builder.add_edge(START, "ask")
    builder.add_edge("ask", "child")
    builder.add_edge("child", END)
    return builder.compile(name=name, checkpointer=InMemorySaver())


def runs_of(graph_name: str) -> list[dict]:
    """Return the recorded runs of the graph named `graph_name`."""
    return [r for r in STORE.snapshot()["runs"] if r["graph_name"] == graph_name]


def types_of(run: dict) -> list[tuple[str, str | None]]:
    """Return a run's events as (type, node) pairs for compact assertions."""
    return [(e["type"], e.get("node")) for e in run["events"]]


@pytest.fixture
def human():
    """Provide an input state with a single human message."""
    return {"messages": [HumanMessage(content="hi")]}

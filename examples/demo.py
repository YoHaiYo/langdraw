"""Demo: a toy ReAct-style graph (fake LLM, no API key) that runs once per page load.

Run from the repository root:
    uv run python examples/demo.py --open
"""

import argparse
import asyncio
import random
import time
from typing import (
    Annotated,
    TypedDict,
)

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langgraph.graph import (
    END,
    START,
    StateGraph,
)
from langgraph.graph.message import add_messages

import langdraw
from langdraw._store import Store

QUESTIONS = ["What is the weather in Seoul?", "What is 123 * 45?", "What is LangGraph?", "Summarize today's news"]
llm = FakeListChatModel(responses=["Let me use a tool.", "Here is what I found.", "I can answer that directly."])


class State(TypedDict):
    """Graph state."""

    messages: Annotated[list[AnyMessage], add_messages]
    tool_rounds: int


@tool
def web_search(query: str) -> str:
    """Search the web (fake)."""
    time.sleep(0.6)
    return f"3 results for '{query}'"


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression (fake)."""
    time.sleep(0.3)
    return "5535"


TOOLS = {"web_search": web_search, "calculator": calculator}


def guard(state: State) -> dict:
    """Validate the input; fails sometimes to show error highlighting."""
    time.sleep(0.3)
    if random.random() < 0.12:
        raise ValueError("input rejected by guard")
    return {"tool_rounds": 0}


def agent(state: State) -> dict:
    """Call the (fake) LLM and maybe request a tool."""
    time.sleep(0.5)
    reply = llm.invoke(state["messages"])
    wants_tool = state["tool_rounds"] < 2 and random.random() < 0.7
    if not wants_tool:
        return {"messages": [AIMessage(content=reply.content)]}
    name = random.choice(list(TOOLS))
    call = {
        "name": name,
        "args": {"query" if name == "web_search" else "expression": "demo"},
        "id": f"call_{random.randint(1000, 9999)}",
    }
    return {"messages": [AIMessage(content=reply.content, tool_calls=[call])]}


def run_tools(state: State) -> dict:
    """Execute the tool calls of the last AI message."""
    last = state["messages"][-1]
    outputs = []
    for call in getattr(last, "tool_calls", []):
        result = TOOLS[call["name"]].invoke(call["args"])
        outputs.append(ToolMessage(content=result, name=call["name"], tool_call_id=call["id"]))
    return {"messages": outputs, "tool_rounds": state["tool_rounds"] + 1}


def summarize(state: State) -> dict:
    """Final formatting step."""
    time.sleep(0.3)
    return {}


def should_continue(state: State) -> str:
    """Route to tools if the last AI message requested any."""
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else "summarize"


def build_graph():
    """Build and compile the demo graph."""
    builder = StateGraph(State)
    builder.add_node("guard1", guard)
    builder.add_node("agent", agent)
    builder.add_node("tools", run_tools)
    builder.add_node("summarize", summarize)
    builder.add_edge(START, "guard1")
    builder.add_edge("guard1", "agent")
    builder.add_conditional_edges("agent", should_continue, {"tools": "tools", "summarize": "summarize"})
    builder.add_edge("tools", "agent")
    builder.add_edge("summarize", END)
    return builder.compile(name="demo_agent")


# Compiled before langdraw.start() on purpose: graphs are picked up at their first run.
graph = build_graph()


def run_on_page_load(loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
    """Queue a trigger each time a viewer page connects (demo only, not public API).

    Args:
        loop: The event loop that consumes the triggers.

    Returns:
        A queue that receives one item per page load or reload.
    """
    triggers: asyncio.Queue = asyncio.Queue()
    original = Store.subscribe

    def subscribe(self: Store):
        """Subscribe as usual, then ask the demo for one run."""
        result = original(self)
        loop.call_soon_threadsafe(triggers.put_nowait, None)
        return result

    Store.subscribe = subscribe
    return triggers


async def main(open_browser: bool) -> None:
    """Start the viewer and run the graph once per page load."""
    triggers = run_on_page_load(asyncio.get_running_loop())
    url = langdraw.start(open_browser=open_browser)
    print(f"Open {url}: each page load or reload runs the graph once. Ctrl+C to stop.")
    count = 0
    while True:
        await triggers.get()
        count += 1
        payload = {"messages": [HumanMessage(content=random.choice(QUESTIONS))], "tool_rounds": 0}
        try:
            if count % 2:
                await asyncio.to_thread(graph.invoke, payload)
            else:
                await graph.ainvoke(payload)
        except ValueError as exc:
            print(f"run {count} failed: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open", action="store_true", help="open the browser")
    args = parser.parse_args()
    try:
        asyncio.run(main(args.open))
    except KeyboardInterrupt:
        pass

"""Event capture: structure registration, event order, errors, interrupts and subgraphs."""

import pytest
from conftest import STORE, build_failing, build_hitl, build_react, runs_of, types_of
from langgraph.types import Command

REACT_EVENTS = [
    ("run_start", None),
    ("node_start", "agent"),
    ("llm_start", "agent"),
    ("llm_end", "agent"),
    ("node_end", "agent"),
    ("node_start", "tools"),
    ("tool_start", "tools"),
    ("tool_end", "tools"),
    ("node_end", "tools"),
    ("node_start", "agent"),
    ("llm_start", "agent"),
    ("llm_end", "agent"),
    ("node_end", "agent"),
    ("run_end", None),
]


def test_graph_structure_is_registered_on_first_run(human):
    """Nodes and edges, including conditional flags, are taken from the compiled graph."""
    graph = build_react("structure")
    graph.invoke(human)

    [described] = [g for g in STORE.snapshot()["graphs"] if g["name"] == "structure"]
    assert {n["id"] for n in described["nodes"]} == {"__start__", "agent", "tools", "__end__"}
    edges = {(e["source"], e["target"]): e["conditional"] for e in described["edges"]}
    assert edges[("agent", "tools")] is True
    assert edges[("tools", "agent")] is False


@pytest.mark.parametrize("method", ["invoke", "stream"])
def test_sync_run_events_in_order(human, method):
    """Sync entry points emit node, LLM and tool events in execution order."""
    graph = build_react(f"sync_{method}")
    if method == "invoke":
        graph.invoke(human)
    else:
        list(graph.stream(human))

    [run] = runs_of(f"sync_{method}")
    assert run["status"] == "success"
    assert types_of(run) == REACT_EVENTS
    tool_end = next(e for e in run["events"] if e["type"] == "tool_end")
    assert tool_end["tool"] == "lookup"
    assert "found q" in tool_end["output"]


@pytest.mark.parametrize("method", ["ainvoke", "astream"])
async def test_async_run_events_in_order(human, method):
    """Async entry points emit the same events as the sync ones."""
    graph = build_react(f"async_{method}")
    if method == "ainvoke":
        await graph.ainvoke(human)
    else:
        async for _ in graph.astream(human):
            pass

    [run] = runs_of(f"async_{method}")
    assert run["status"] == "success"
    assert types_of(run) == REACT_EVENTS


def test_each_call_is_a_separate_run(human):
    """Every top-level call is its own run, while the structure is registered once."""
    graph = build_react("repeat")
    graph.invoke(human)
    graph.invoke(human)
    assert len(runs_of("repeat")) == 2
    # The structure is registered once, however many times the graph runs.
    assert len([g for g in STORE.snapshot()["graphs"] if g["name"] == "repeat"]) == 1


def test_node_error_marks_run_as_error():
    """A raising node is reported as node_error and fails the run."""
    graph = build_failing("failing")
    with pytest.raises(RuntimeError):
        graph.invoke({"x": "a"})

    [run] = runs_of("failing")
    assert run["status"] == "error"
    error = next(e for e in run["events"] if e["type"] == "node_error")
    assert error["node"] == "boom"
    assert "kaboom" in error["error"]


def test_interrupt_is_not_an_error_and_subgraph_is_not_a_separate_run():
    """Interrupts are not errors, resume is a new run, and subgraphs stay inside their parent node."""
    graph = build_hitl("hitl")
    config = {"configurable": {"thread_id": "t1"}}

    first = graph.invoke({"x": "a"}, config)
    assert "__interrupt__" in first
    graph.invoke(Command(resume="b"), config)

    interrupted, resumed = runs_of("hitl")
    assert interrupted["status"] == "interrupted"
    assert ("node_interrupt", "ask") in types_of(interrupted)
    assert not any(t.endswith("_error") for t, _ in types_of(interrupted))

    assert resumed["status"] == "success"
    assert ("node_end", "child") in types_of(resumed)
    # The compiled subgraph runs inside "child"; it must not show up as its own run.
    assert runs_of("hitl_sub") == []

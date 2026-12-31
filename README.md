<img src="https://raw.githubusercontent.com/YoHaiYo/langdraw/main/assets/logo.svg" alt="langdraw logo" width="88">

# langdraw

[![PyPI](https://img.shields.io/pypi/v/langdraw)](https://pypi.org/project/langdraw/)
[![Python](https://img.shields.io/pypi/pyversions/langdraw)](https://pypi.org/project/langdraw/)
[![CI](https://github.com/YoHaiYo/langdraw/actions/workflows/ci.yml/badge.svg)](https://github.com/YoHaiYo/langdraw/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/YoHaiYo/langdraw/blob/main/LICENSE)

**See your LangGraph agent think, live in a browser tab.**
Local only · no account · one line to start.

langdraw is a **live flow visualizer and debugger for [LangGraph](https://github.com/langchain-ai/langgraph) agents**, installed from PyPI as `langdraw`. It draws the graph your code builds and lights up the path each run takes, with every node's input and output, LLM call and tool call.

> 🚧 **Status: early prototype (0.x).** Usable for day-to-day development; the API may still change.

![langdraw demo: a run lights up the graph live, then the timeline is stepped through with the arrow keys](https://raw.githubusercontent.com/YoHaiYo/langdraw/main/assets/demo.gif)

## 🎯 Why langdraw

To understand an agent today, you open file after file and assemble the graph in your head:
nodes, edges, conditional routes, subgraphs and tools spread across a codebase.

- 🖼️ `draw_mermaid()` shows the **static** structure, not the path a run actually took.
- 🏢 Observability platforms show runs, but need **accounts, servers and setup**, and your data leaves your machine.

langdraw fills the gap in between: **run your app once and watch the real flow.**
Instead of reading code to guess what happens, you see what happened.

## 🌟 The goal

> **The DevTools of LangGraph.** Something you keep open next to your editor while you build, test and debug agents,
> the way you keep browser DevTools open while building a web page.

### Principles

| | |
| --- | --- |
| ⚡ **Zero setup** | One install plus at most one line. Ultimately, zero code changes. |
| 🔒 **Local only** | No cloud, no account, no API key. Nothing leaves your machine. |
| 🎯 **Only what you need** | Collect exactly the events needed to draw the flow. Not an "everything" platform. |
| 🏃 **Your app, as usual** | Observe your own script, FastAPI server or test run. No separate server to host the graph. |
| 📂 **Open data** | Everything exports as JSON. Build on it however you like. |

### Not a goal

Production monitoring, alerting, prompt management, evals, cost analytics, team accounts.
langdraw is not a replacement for Langfuse or LangSmith; it is the tool you keep open **while developing**.

## 🚀 Quick start

**1. Install**

```bash
uv add langdraw        # uv project
pip install langdraw   # or with pip
```

**2. Add one line** before your graph runs

```python
import langdraw

langdraw.start()  # viewer at http://127.0.0.1:7777
```

**3. Run your app as usual** (script, FastAPI server or tests), open http://127.0.0.1:7777 and watch your graph light up.

> 💡 Call `start()` in the same process that runs the graph. Graphs compiled before `start()` are picked up too.

🧪 **Try it without an API key.** Clone the repo and run the demo, a toy agent with a fake LLM that runs every few seconds:

```bash
git clone https://github.com/YoHaiYo/langdraw.git
cd langdraw
uv run python examples/demo.py --open
```

## 👀 What you see

- 🗺️ **Graph**: nodes and edges (dashed = conditional). The running node glows 🟡, the path taken turns 🟢, errors 🔴, interrupts 🟣.
- 📜 **Runs**: recent runs, kept in memory (30 by default).
- 🔍 **Details**: click a node for each visit's input and output, plus the LLM and tool calls inside it.
- ⏱️ **Timeline**: every event of the run, in order.
- 📦 **Export JSON**: the structure and all recorded runs.

## ✅ What gets captured

- Any compiled LangGraph graph (`StateGraph.compile()`, prebuilt agents), via `invoke`, `stream`, `ainvoke` and `astream`.
- LLM calls made through LangChain chat models, and tools called as LangChain tools (`@tool`, `ToolNode`).
- Interrupts (human-in-the-loop), shown as waiting rather than as errors.

## ⚙️ Options

```python
langdraw.start(port=7777, host="127.0.0.1", open_browser=False, max_runs=30)
```

Set `LANGDRAW_DISABLE=1` to turn it into a no-op.

## 🗺️ Roadmap

- [x] **v0.1, live flow**: auto-detected graphs, live highlighting, node details, timeline, JSON export
- [ ] **v0.2, zero code changes**: `langdraw run python main.py` / `langdraw run uvicorn app:app`, single-file HTML export, subgraphs, multi-process and `--reload` support
- [ ] **v0.3, depth**: replay past runs step by step, diff two runs, pytest plugin, parallel `Send` branches
- [ ] **Later**: LangGraph JS, adapters for other agent frameworks

## ⚠️ Known limitations

- If the port is taken, your app keeps running without the viewer.
- With `uvicorn --reload` or multiple workers, each process keeps its own history, lost on restart.
- Nodes inside subgraphs are not shown yet (a subgraph appears as one node).

## 🛠️ Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Requires Python 3.11+ and LangGraph 1.x. Contributor guidelines: [AGENTS.md](https://github.com/YoHaiYo/langdraw/blob/main/AGENTS.md).

## 📄 License

[MIT](https://github.com/YoHaiYo/langdraw/blob/main/LICENSE)
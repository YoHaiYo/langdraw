# AGENTS.md

Guidelines for AI agents and contributors working on langdraw.

langdraw shows a LangGraph app's graph and its live execution in a local browser tab. `langdraw.start()` is the only public API.

## Commands

```bash
uv sync                          # install dependencies
uv run pytest                    # tests
uv run ruff check .              # lint (includes docstring rules)
uv run ruff format .             # format
uv run python examples/demo.py --open   # try the viewer without an API key
```

Before finishing any change, `ruff check`, `ruff format --check` and `pytest` must all pass.

## Layout

```
src/langdraw/        the package; modules starting with "_" are internal
  static/index.html  the viewer (single file, no build step)
tests/               pytest suite
examples/            runnable examples (not shipped in the package)
```

## Rules

### Docstrings
- Every module, class and function has a docstring. This includes private (`_name`) and nested functions, and tests.
- Use Google style. Start with a one-line summary sentence. Add `Args:`, `Returns:` and `Raises:` sections when the function is not trivial.
- Ruff enforces docstrings on public code only. Private and nested functions are checked in review, so do not skip them.
- In `static/index.html`, give every top-level JS function a one-line `/** ... */` comment.

### English only
- Code, identifiers, comments, docstrings, log and error messages, viewer UI text, README and other repository docs are all written in English.

### Code
- Never break the user's app. langdraw hooks run inside other people's programs, so catch exceptions in hooks and degrade to a warning.
- Keep the public API small. New internals go in `_`-prefixed modules or names.
- Always pass `encoding="utf-8"` to `open()`, `read_text()` and `write_text()`. The default encoding differs by OS.
- Record user-visible changes under `## [Unreleased]` in `CHANGELOG.md`.

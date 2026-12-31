# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.2] - 2026-12-31

### Added
- "Show all" button on shortened inputs and outputs; the full text is kept on the server (`/api/full`) and included in the JSON export.
- Warning badge on nodes (and node visits) where an LLM or tool call failed inside, e.g. a retried 503.
- Note explaining step numbers when a run continues an existing thread (checkpointer).
- GitHub link in the viewer header.
- Project logo (`assets/logo.svg`), shown in the viewer header, the browser tab and the README.

### Changed
- Long previews keep the start and the end (500 + 1500 characters) instead of only the start, so the newest messages stay visible. Long lists keep their first 10 and last 40 items.
- README intro now states what langdraw is (a live flow visualizer for LangGraph agents) and PyPI keywords were added, to tell it apart from other projects with the same name.

## [0.1.1] - 2026-12-31

### Added
- Timeline stepping: click an event or use the arrow keys; the selected row is highlighted and the details panel opens the matching node visit.
- Copy and Download buttons that export the graph as a PNG image.
- Help modal explaining how to use the timeline.

### Changed
- The timeline is now its own column next to the details panel.
- Thin dark scrollbars and inline SVG icons (the viewer still needs no network).
- The demo runs the graph once per page load instead of on a timer.
- README: install from PyPI with `uv add langdraw` or `pip install langdraw`.

### Fixed
- `langdraw.__version__` now reports the installed package version (0.1.0 reported "0.0.1").

## [0.1.0] - 2026-12-31

### Added
- `langdraw.start()`: local viewer (stdlib HTTP server + Server-Sent Events) at http://127.0.0.1:7777.
- Automatic capture of every compiled LangGraph graph via `Pregel.stream` / `Pregel.astream`; structure registered on first run.
- Events for runs, nodes, LLM calls and tool calls; interrupts distinguished from errors.
- Single-file viewer: live graph highlighting, run list, node details, timeline, JSON export.

[Unreleased]: https://github.com/YoHaiYo/langdraw/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/YoHaiYo/langdraw/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/YoHaiYo/langdraw/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/YoHaiYo/langdraw/releases/tag/v0.1.0

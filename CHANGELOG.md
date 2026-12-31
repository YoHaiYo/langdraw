# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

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

[Unreleased]: https://github.com/YoHaiYo/langdraw/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/YoHaiYo/langdraw/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/YoHaiYo/langdraw/releases/tag/v0.1.0

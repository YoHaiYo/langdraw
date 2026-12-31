# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed
- `langdraw.__version__` now reports the installed package version (0.1.0 reported "0.0.1").

## [0.1.0] - 2026-12-31

### Added
- `langdraw.start()`: local viewer (stdlib HTTP server + Server-Sent Events) at http://127.0.0.1:7777.
- Automatic capture of every compiled LangGraph graph via `Pregel.stream` / `Pregel.astream`; structure registered on first run.
- Events for runs, nodes, LLM calls and tool calls; interrupts distinguished from errors.
- Single-file viewer: live graph highlighting, run list, node details, timeline, JSON export.

[Unreleased]: https://github.com/YoHaiYo/langdraw/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/YoHaiYo/langdraw/releases/tag/v0.1.0

"""In-memory store shared by the callback handlers and the local HTTP server."""

import itertools
import queue
import threading
from collections import deque
from typing import Any

MAX_EVENTS_PER_RUN = 2000
SUBSCRIBER_QUEUE_SIZE = 10000


class Store:
    """Thread-safe store of graph structures, runs and live subscribers.

    Every mutation is published to subscribers while holding the lock, so all
    clients see events in the same order as they were recorded.
    """

    def __init__(self, max_runs: int = 30) -> None:
        """Create an empty store keeping at most `max_runs` recent runs."""
        self._lock = threading.Lock()
        self._seq = itertools.count(1)
        self._graphs: dict[str, dict[str, Any]] = {}
        self._runs: deque[dict[str, Any]] = deque(maxlen=max_runs)
        self._subscribers: list[queue.Queue] = []
        self._full: dict[str, dict[int, str]] = {}  # run_id -> seq -> full text of a shortened preview

    def add_graph(self, graph: dict[str, Any]) -> None:
        """Register a graph structure; structures already known are ignored."""
        with self._lock:
            if graph["graph_id"] in self._graphs:
                return
            self._graphs[graph["graph_id"]] = graph
            self._publish({"kind": "graph", "data": graph})

    def add_run(self, run: dict[str, Any]) -> None:
        """Register a new run (its run_start event is added separately)."""
        with self._lock:
            if len(self._runs) == self._runs.maxlen:
                self._full.pop(self._runs[0]["run_id"], None)  # the oldest run is about to drop out
            self._runs.append(run)

    def add_event(self, run: dict[str, Any], event: dict[str, Any], full: str | None = None) -> None:
        """Append an event to a run and broadcast it.

        Args:
            run: The run the event belongs to.
            event: The event; its "seq" is assigned here.
            full: The full text behind a shortened preview. It is kept on the
                server and fetched on demand, so live messages stay small.
        """
        with self._lock:
            event["seq"] = next(self._seq)
            if len(run["events"]) < MAX_EVENTS_PER_RUN:
                run["events"].append(event)
                if full is not None:
                    self._full.setdefault(run["run_id"], {})[event["seq"]] = full
            if event["type"] == "run_end":
                run["status"] = event.get("status", "success")
                run["duration_ms"] = event.get("t_ms")
            self._publish({"kind": "event", "data": event})

    def snapshot(self, include_full: bool = False) -> dict[str, Any]:
        """Return a copy of everything recorded so far.

        Args:
            include_full: Add a "full" field to shortened events (used by the export).

        Returns:
            A dict with "graphs" and "runs".
        """
        with self._lock:
            snap = self._snapshot_unlocked()
            if include_full:
                for run in snap["runs"]:
                    texts = self._full.get(run["run_id"], {})
                    run["events"] = [{**e, "full": texts[e["seq"]]} if e["seq"] in texts else e for e in run["events"]]
            return snap

    def get_full(self, run_id: str, seq: int) -> str | None:
        """Return the full text behind a shortened preview, or None if it is not kept."""
        with self._lock:
            return self._full.get(run_id, {}).get(seq)

    def subscribe(self) -> tuple[queue.Queue, dict[str, Any]]:
        """Register a live subscriber and atomically return the current snapshot."""
        q: queue.Queue = queue.Queue(maxsize=SUBSCRIBER_QUEUE_SIZE)
        with self._lock:
            self._subscribers.append(q)
            return q, self._snapshot_unlocked()

    def unsubscribe(self, q: queue.Queue) -> None:
        """Remove a live subscriber."""
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _snapshot_unlocked(self) -> dict[str, Any]:
        """Build a snapshot; the caller must hold the lock."""
        return {
            "graphs": list(self._graphs.values()),
            "runs": [{**run, "events": list(run["events"])} for run in self._runs],
        }

    def _publish(self, message: dict[str, Any]) -> None:
        """Queue a message for every subscriber; the caller must hold the lock."""
        for q in list(self._subscribers):
            try:
                q.put_nowait(message)
            except queue.Full:
                # A client that stopped reading is dropped instead of blocking the app.
                self._subscribers.remove(q)

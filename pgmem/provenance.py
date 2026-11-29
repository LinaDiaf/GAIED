"""
Adapter to Flowcept, the single source of truth for execution provenance. The memory keeps references to Flowcept
tasks (each observation carries the task id of its computation); this adapter gives the analysis agent the records
Flowcept publishes online, on its Redis channel (mq enabled, db_flush_mode online: the "interception" channel of
GAIED's deployment). Nothing read here is copied into the memory.
"""
from __future__ import annotations

import ast
import json
import os
import threading

from .domain import DOMAIN

RELEVANT_SUBTYPES = {"tool_call", "parsl_task", "llm_call", "langgraph_node", "academy_lifecycle"}


def as_dict(v) -> dict:
    if isinstance(v, dict):
        return v
    if isinstance(v, str):
        try:
            d = ast.literal_eval(v)
            return d if isinstance(d, dict) else {}
        except (ValueError, SyntaxError):
            try:
                d = json.loads(v)
                return d if isinstance(d, dict) else {}
            except ValueError:
                return {}
    return {}


def as_float(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def entity_of(rec: dict) -> str | None:
    """The entity a computation record used (read by the domain)."""
    return DOMAIN.entity_of(rec)


def is_relevant(rec: dict) -> bool:
    """Event filtering: only the records the analysis agent uses."""
    return rec.get("type") in (None, "task") and rec.get("subtype") in RELEVANT_SUBTYPES


class StreamProvenance:
    """Online: listens to Flowcept's Redis channel in a background thread; poll() returns what arrived."""

    def __init__(self, host: str = "localhost", port: int = 6379, channel: str = "interception") -> None:
        import msgpack
        import redis
        self._msgpack = msgpack
        self._seen: set[tuple] = set()           # Flowcept publishes a task more than once (start, end)
        self._pending: list[dict] = []
        self._lock = threading.Lock()
        self._r = redis.Redis(host=host, port=port)
        self._ps = self._r.pubsub(ignore_subscribe_messages=True)
        self._ps.psubscribe(channel)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                m = self._ps.get_message(timeout=1.0)
            except Exception:  # noqa: BLE001 - connection lost: keep trying
                self._stop.wait(2.0)
                continue
            if not m or m.get("type") != "pmessage":
                continue
            try:
                rec = self._msgpack.loads(m["data"])
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(rec, dict) or not is_relevant(rec) or not rec.get("task_id"):
                continue
            key = (rec["task_id"], str(rec.get("status")))
            if key not in self._seen:
                self._seen.add(key)
                with self._lock:
                    self._pending.append(rec)

    def poll(self) -> list[dict]:
        with self._lock:
            out, self._pending = self._pending, []
        return out

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)
        self._ps.close()


def flowcept_online(settings_path: str | None = None) -> bool:
    """True when the Flowcept settings in use publish online (mq enabled and db_flush_mode online)."""
    path = settings_path or os.environ.get("FLOWCEPT_SETTINGS_PATH")
    if not path or not os.path.exists(path):
        return False
    import yaml
    s = yaml.safe_load(open(path)) or {}
    return bool((s.get("mq") or {}).get("enabled")) and (s.get("project") or {}).get("db_flush_mode") == "online"


def make_source(redis_host: str, redis_port: int) -> "StreamProvenance | None":
    """Flowcept's online channel, on the broker of the Flowcept settings in use; None when Flowcept does not
    publish online (the analysis agent then works from the memory alone)."""
    if not flowcept_online():
        return None
    import yaml
    mq = (yaml.safe_load(open(os.environ["FLOWCEPT_SETTINGS_PATH"])) or {}).get("mq") or {}
    return StreamProvenance(mq.get("host", redis_host), int(mq.get("port", redis_port)))

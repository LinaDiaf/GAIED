"""
Adapter to Flowcept, the single source of truth for execution provenance. Nothing read here is stored in memory:
memory entries keep ProvRefs, and the analysis agent resolves them through this adapter when it needs details.

Sources (all verified against the Flowcept used by GAIED, see tests):
  JsonlProvenance    the buffer files Flowcept dumps at the end of a run (GAIED's default, offline mode)
  StreamProvenance   the Redis pub/sub channel Flowcept publishes to in online mode (mq.enabled, db_flush_mode online);
                     records are kept in a bounded in-process window only, for traversal, never persisted
"""
from __future__ import annotations

import ast
import glob
import json
import os
import threading
from collections import OrderedDict, defaultdict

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


def is_computation(rec: dict) -> bool:
    """A computation of the domain's quantity (its tool call or its task)."""
    return DOMAIN.computation is not None and rec.get("activity_id") == DOMAIN.computation \
        and rec.get("subtype") in ("tool_call", "parsl_task")


def duration_of(rec: dict) -> float | None:
    """Seconds a task took: ended_at - started_at, else the elapsed time an LLM call records in its metadata."""
    start, end = as_float(rec.get("started_at")), as_float(rec.get("ended_at"))
    if start is not None and end is not None and end >= start:
        return end - start
    ms = as_float(as_dict(rec.get("custom_metadata")).get("elapsed_ms"))
    return ms / 1000.0 if ms is not None else None


def brief(rec: dict) -> dict:
    """The few fields of a record that identify it in a chain, a tree or a report."""
    out = {"task_id": rec.get("task_id"), "subtype": rec.get("subtype"), "activity_id": rec.get("activity_id"),
           "status": rec.get("status"), "workflow_id": rec.get("workflow_id")}
    return {k: v for k, v in out.items() if v is not None}


def is_relevant(rec: dict) -> bool:
    """Event filtering: only the records the analysis agent uses."""
    return rec.get("type") in (None, "task") and rec.get("subtype") in RELEVANT_SUBTYPES


class ProvenanceIndex:
    """Bounded window of provenance records, indexed by task id, with the traversal the analysis agent needs."""

    def __init__(self, max_records: int = 20000) -> None:
        self.by_id: OrderedDict[str, dict] = OrderedDict()
        self.max = max_records
        self.lock = threading.Lock()

    def add(self, rec: dict) -> bool:
        tid = rec.get("task_id")
        if not tid:
            return False
        with self.lock:
            new = tid not in self.by_id
            self.by_id[tid] = {**self.by_id.get(tid, {}), **rec}
            while len(self.by_id) > self.max:
                self.by_id.popitem(last=False)
        return new

    def get(self, task_id: str) -> dict | None:
        return self.by_id.get(task_id)

    def records(self) -> list[dict]:
        with self.lock:
            return list(self.by_id.values())

    def computations(self) -> list[dict]:
        return [r for r in self.records() if is_computation(r)]

    def downstream(self, task_id: str) -> list[dict]:
        """Tasks that may have used the output of `task_id`: its children (parent_task_id), and, because GAIED keeps
        results in the agent's LangGraph state, the later LangGraph nodes of the agent's graph workflow (found
        through the tool_call record of the same entity)."""
        src = self.get(task_id)
        if src is None:
            return []
        recs = self.records()
        out = {r["task_id"]: r for r in recs if r.get("parent_task_id") == task_id}
        ent, end = entity_of(src), as_float(src.get("ended_at")) or 0.0
        graph_wfs = {r.get("workflow_id") for r in recs if r.get("subtype") == "tool_call" and entity_of(r) == ent
                     and r.get("campaign_id") == src.get("campaign_id")}
        if src.get("subtype") == "tool_call":
            graph_wfs.add(src.get("workflow_id"))
        for r in recs:
            if (r.get("subtype") == "langgraph_node" and r.get("workflow_id") in graph_wfs
                    and (as_float(r.get("started_at")) or 0.0) >= end):
                out[r["task_id"]] = r
        return sorted(out.values(), key=lambda r: as_float(r.get("started_at")) or 0.0)

    # ------------------------------------------------------------------ hierarchy
    def path(self, task_id: str) -> list[dict]:
        """The chain from the topmost known ancestor down to the task (through parent_task_id), as brief dicts.
        A parent that is not in the window ends the chain."""
        chain, cur, seen = [], self.get(task_id), set()
        while cur is not None and cur.get("task_id") not in seen and len(chain) < 20:
            seen.add(cur.get("task_id"))
            chain.append(cur)
            cur = self.get(cur.get("parent_task_id") or "")
        return [brief(r) for r in reversed(chain)]

    def nodes(self, workflow_id: str) -> list[dict]:
        """The LangGraph node records of one workflow, in the order they started."""
        nodes = [r for r in self.records() if r.get("workflow_id") == workflow_id
                 and r.get("subtype") == "langgraph_node"]
        return sorted(nodes, key=lambda r: as_float(r.get("started_at")) or 0.0)

    def sequence(self, workflow_id: str) -> list[str]:
        """The names of the LangGraph nodes of one workflow, in the order they started."""
        return [str(r.get("activity_id")) for r in self.nodes(workflow_id)]

    def tree(self, campaign_id: str | None = None) -> list[dict]:
        """The execution as a hierarchy: workflow -> graph run (the shared parent of the LangGraph nodes) -> node ->
        tool call / computation. A record whose parent is not in the window is placed under its workflow (or under
        a graph run that groups the records of the same missing parent); records without a time (LLM calls) come
        after those with one, in the order they arrived. Each node: brief fields, duration_s, children."""
        recs = [r for r in self.records() if campaign_id is None or r.get("campaign_id") in (None, campaign_id)]
        ids = {r["task_id"] for r in recs}
        order = {r["task_id"]: i for i, r in enumerate(recs)}

        def sort_key(r: dict) -> tuple:
            t = as_float(r.get("started_at"))
            return (0, t, order[r["task_id"]]) if t is not None else (1, 0.0, order[r["task_id"]])

        kids: dict[str, list[dict]] = defaultdict(list)
        tops: dict[tuple, list[dict]] = defaultdict(list)
        for r in recs:
            parent = r.get("parent_task_id")
            if parent in ids and parent != r["task_id"]:
                kids[parent].append(r)
            else:
                tops[(r.get("workflow_id"), parent)].append(r)

        def node(r: dict, seen: frozenset) -> dict:
            d = {**brief(r), "duration_s": duration_of(r), "children": []}
            if r["task_id"] not in seen:
                d["children"] = [node(c, seen | {r["task_id"]}) for c in sorted(kids[r["task_id"]], key=sort_key)]
            return {k: v for k, v in d.items() if v is not None}

        workflows: dict = {}
        for (wf, parent), rs in tops.items():
            w = workflows.setdefault(wf, {"task_id": wf, "subtype": "workflow", "workflow_id": wf, "children": []})
            items = [node(r, frozenset()) for r in sorted(rs, key=sort_key)]
            w["children"].extend(items if parent is None else
                                 [{"task_id": parent, "subtype": "graph_run", "workflow_id": wf, "children": items}])
        return list(workflows.values())


class JsonlProvenance:
    """Flowcept buffer files. With `campaign_id`, only the files of that campaign."""

    def __init__(self, pattern: str = "output/flowcept_buffer_*.jsonl", campaign_id: str | None = None,
                 skip_existing: bool = False) -> None:
        self.pattern, self.campaign_id = pattern, campaign_id
        self.index = ProvenanceIndex()
        self._offsets: dict[str, int] = {}
        if skip_existing:            # online use: files of earlier campaigns are not new events
            for path in glob.glob(pattern):
                self._offsets[path] = os.path.getsize(path)

    def poll(self) -> list[dict]:
        """New relevant records since the last call (files are re-read from where they were left)."""
        new = []
        for path in sorted(glob.glob(self.pattern)):
            start = self._offsets.get(path, 0)
            try:
                with open(path, encoding="utf-8") as fh:
                    fh.seek(start)
                    for line in fh:
                        if not line.strip():
                            continue
                        try:
                            rec = json.loads(line)
                        except ValueError:
                            continue
                        if self.campaign_id and rec.get("campaign_id") not in (None, self.campaign_id):
                            continue
                        if is_relevant(rec) and self.index.add(rec):
                            new.append(rec)
                    self._offsets[path] = fh.tell()
            except OSError:
                continue
        return new


class StreamProvenance:
    """Online: listens to Flowcept's Redis channel in a background thread; poll() returns what arrived."""

    def __init__(self, host: str = "localhost", port: int = 6379, channel: str = "interception") -> None:
        import msgpack
        import redis
        self._msgpack = msgpack
        self.index = ProvenanceIndex()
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
            if isinstance(rec, dict) and is_relevant(rec) and self.index.add(rec):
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


def make_source(kind: str, redis_host: str, redis_port: int, jsonl_glob: str, campaign_id: str | None,
                online: bool = True):
    """auto: the online stream when Flowcept publishes online, else the JSONL files."""
    if kind == "none":
        return None
    if kind == "stream" or (kind == "auto" and flowcept_online()):
        s = os.environ.get("FLOWCEPT_SETTINGS_PATH")
        host, port = redis_host, redis_port
        if s and os.path.exists(s):
            import yaml
            mq = (yaml.safe_load(open(s)) or {}).get("mq") or {}
            host, port = mq.get("host", host), int(mq.get("port", port))
        return StreamProvenance(host, port)
    return JsonlProvenance(jsonl_glob, campaign_id, skip_existing=online)


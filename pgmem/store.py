"""
The shared persistent memory in Redis (already part of GAIED's deployment): five spaces, each with its own keys and
its own topic, and one graph of typed relations across them (pgmem/graph.py). Namespace `pgmem:{ns}`.

  {S}:n:{id}          a node of space S (JSON)               {S}:idx    its ids by creation time (sorted set)
  {S}:key:{key}       ids of space S with that exact key     {S}:topic  the space's topic (Redis Stream)
  graph:...           edges and entity nodes (pgmem/graph.py)
  S5:inbox:{agent}    guidance for an agent ("*": every agent), by creation time; S5:cursor:{agent}: last read
  delivered:{id}      when each agent received a guidance node or was shown a fact or a procedure (agent -> time)
  lock:{entity}       the per-entity lock of a computation
  goal                the campaign goal (pgmem/goal.py)
  ops                 operational events (retrievals, waits, deliveries): for the evaluation, read by no rule
  emb                 cached embeddings of nodes (semantic retrieval)
  analyzer:...        the analysis agent's own working state (counters, indexes, task queue, statistics)

Separation is structural. A space is written through its own method only, by its own writer (add() checks the
author against WRITERS); a topic carries the events of one space; the analysis agent subscribes to the topics of S1
and S2 only, so it never reacts to what it writes itself.
"""
from __future__ import annotations

import json
from contextlib import contextmanager

import redis

from .domain import DOMAIN
from .graph import GraphStore, node_type
from .schema import ANALYST, CODE, SPACES, TYPES, Node, entity_node, feature_node, now

# who may write each space: code (S1), any scientific agent (S2: an agent only for itself), the analysis agent
WRITERS = {"S1": {CODE}, "S3": {ANALYST}, "S4": {ANALYST}, "S5": {ANALYST}}


def normalize(text: str) -> str:
    return " ".join((text or "").lower().split()).strip(" .")


class MemoryStore:
    def __init__(self, client: redis.Redis, namespace: str = "default") -> None:
        self.r = client
        self.ns = f"pgmem:{namespace}"
        self.graph = GraphStore(client, self._k("graph"), self.exists)

    @classmethod
    def connect(cls, host: str = "localhost", port: int = 6379, namespace: str = "default") -> "MemoryStore":
        return cls(redis.Redis(host=host, port=port, decode_responses=True), namespace)

    def _k(self, *parts: str) -> str:
        return ":".join([self.ns, *parts])

    def topic(self, space: str) -> str:
        return self._k(space, "topic")

    @contextmanager
    def _lock(self, name: str):
        lock = self.r.lock(self._k("mutex", name), timeout=10, blocking_timeout=10)
        lock.acquire()
        try:
            yield
        finally:
            try:
                lock.release()
            except redis.exceptions.LockError:
                pass

    # ------------------------------------------------------------------ goal
    def set_goal(self, goal: str) -> None:
        """The campaign goal, written only if absent: the first process that starts decides it."""
        if goal:
            self.r.setnx(self._k("goal"), goal)

    def goal(self) -> str:
        return self.r.get(self._k("goal")) or ""

    def goal_text(self) -> str:
        return f"Campaign goal: {g}" if (g := self.goal()) else ""

    # ------------------------------------------------------------------ nodes
    def exists(self, node: str) -> bool:
        t = node_type(node)
        if t in TYPES:
            return bool(self.r.exists(self._k(TYPES[t], "n", node)))
        return self.graph.is_entity(node)

    def created_at(self, node: str) -> float:
        n = self.get(node)
        return n.created_at if n is not None else 0.0      # entities are timeless

    def entity(self, x: str) -> str:
        """The node of an entity, created with its features (HAS_FEATURE, from the domain) the first time."""
        node = entity_node(x)
        if not self.graph.is_entity(node):
            self.graph.add_entity(node)
            for f in sorted(DOMAIN.features(node[4:])):
                self.graph.add_entity(feature_node(f))
                self.graph.add(node, feature_node(f), "HAS_FEATURE", "domain")
        return node

    def feature(self, name: str) -> str:
        node = feature_node(name)
        self.graph.add_entity(node)
        return node

    def _save(self, n: Node) -> None:
        pipe = self.r.pipeline()
        pipe.set(self._k(n.space, "n", n.id), json.dumps(n.to_dict(), default=str))
        pipe.zadd(self._k(n.space, "idx"), {n.id: n.created_at})
        if n.key:
            pipe.sadd(self._k(n.space, "key", n.key), n.id)
        pipe.execute()

    def add(self, n: Node, event: dict | None = None, publish: bool = True) -> str:
        """Write a node in its space and publish it on the space's topic (publish=False: the writer publishes it
        once its relations are written). Only the space's writer may write it; in S2 an agent writes only its own
        nodes (their author)."""
        allowed = WRITERS.get(n.space)
        if allowed is not None and n.author not in allowed:
            raise PermissionError(f"{n.author} cannot write {n.space}")
        self._save(n)
        if publish:
            self.announce(n, event)
        return n.id

    def announce(self, n: Node, event: dict | None = None) -> None:
        self.publish(n.space, f"{n.type}:{n.kind}" if n.kind else n.type, {"node": n.id, **(event or {})})

    def add_observation(self, n: Node) -> tuple[str, bool]:
        """S1: a repeated computation of the same entity, under the same conditions, with the same outcome, is
        merged into the existing observation (its Flowcept task is appended). Returns (id, merged)."""
        with self._lock(f"obs:{n.key}"):
            for o in self.by_key("S1", n.key):
                if all(o.data.get(k) == n.data.get(k) for k in ("value", "failure_class", "conditions")):
                    added = [p for p in n.prov if p not in o.prov]
                    o.prov.extend(added)
                    self._save(o)
                    self.publish("S1", "obs:merged", {"node": o.id, "prov": added})
                    return o.id, True
            return self.add(n), False

    def get(self, node_id: str) -> Node | None:
        t = node_type(node_id)
        if t not in TYPES:
            return None
        raw = self.r.get(self._k(TYPES[t], "n", node_id))
        return Node.from_dict(json.loads(raw)) if raw else None

    def get_many(self, ids) -> list[Node]:
        ids = [i for i in ids if node_type(i) in TYPES]
        raws = self.r.mget([self._k(TYPES[node_type(i)], "n", i) for i in ids]) if ids else []
        return [Node.from_dict(json.loads(x)) for x in raws if x]

    def by_key(self, space: str, key: str) -> list[Node]:
        return sorted(self.get_many(self.r.smembers(self._k(space, "key", key))), key=lambda n: -n.created_at)

    def recent(self, space: str, limit: int = 50, types: tuple | None = None) -> list[Node]:
        nodes = self.get_many(self.r.zrevrange(self._k(space, "idx"), 0, max(0, limit - 1)))
        return [n for n in nodes if types is None or n.type in types]

    def all(self, space: str, types: tuple | None = None) -> list[Node]:
        nodes = self.get_many(self.r.zrange(self._k(space, "idx"), 0, -1))
        return [n for n in nodes if types is None or n.type in types]

    def count(self, space: str) -> int:
        return int(self.r.zcard(self._k(space, "idx")))

    # ------------------------------------------------------------------ relations
    def link(self, source: str, target: str, relation: str, by: str, origin: str = "deterministic",
             **props) -> tuple[str, bool]:
        """An edge, under the three invariants of pgmem/graph.py: written by the writer of its source, pointing
        to a node that existed before its source, of an allowed type."""
        src = self.get(source)
        if src is not None and src.author != by:
            raise PermissionError(f"{by} cannot add edges from {source} (written by {src.author})")
        if src is not None and node_type(target) in TYPES and self.created_at(target) > src.created_at:
            raise ValueError(f"{relation}: {target} is newer than {source} (edges point to earlier nodes)")
        return self.graph.add(source, target, relation, by, origin, **props)

    # ------------------------------------------------------------------ topics and operational events
    def publish(self, space: str, event: str, payload: dict) -> str:
        return self.r.xadd(self.topic(space), {"event": event, "payload": json.dumps(payload, default=str),
                                               "t": str(now())})

    def emit(self, event: str, payload: dict) -> str:
        """An operational event (retrieval, wait, delivery): logged for the evaluation, read by no rule."""
        return self.r.xadd(self._k("ops"), {"event": event, "payload": json.dumps(payload, default=str),
                                            "t": str(now())})

    # ------------------------------------------------------------------ S5 delivery
    def add_guidance(self, g: Node) -> str:
        gid = self.add(g)
        self.r.zadd(self._k("S5", "inbox", g.data["target"]), {gid: g.created_at})
        return gid

    def remind_guidance(self, gid: str, target: str) -> int:
        """Deliver existing guidance again (a reminder): it goes back into the inbox, dated now, and its round goes up
        by one; the guidance node itself is not changed. Returns the new round."""
        pipe = self.r.pipeline()
        pipe.zadd(self._k("S5", "inbox", target), {gid: now()})
        pipe.hincrby(self._k("S5", "round"), gid, 1)
        rnd = pipe.execute()[1]
        return int(rnd) + 1                       # round 1 is the first delivery, never stored

    def guidance_round(self, gid: str) -> int:
        """1 for guidance delivered once; n for guidance delivered again n - 1 times."""
        return int(self.r.hget(self._k("S5", "round"), gid) or 0) + 1

    def pending_guidance(self, agent: str) -> list[Node]:
        """Guidance for this agent (or for all) put in its inbox since it last read it (created or reminded):
        O(log n) per read."""
        cursor = float(self.r.get(self._k("S5", "cursor", agent)) or 0)
        ids = []
        for box in (agent, "*"):
            ids += self.r.zrangebyscore(self._k("S5", "inbox", box), f"({cursor}", "+inf")
        return sorted(self.get_many(dict.fromkeys(ids)), key=lambda g: g.created_at)

    def mark_delivered(self, items: list[Node], agent: str, node: str) -> None:
        """Record that an agent received guidance or was shown facts or procedures (its next episode is INFORMED_BY
        them, and assessed on them)."""
        t = now()
        pipe = self.r.pipeline()
        for n in items:
            pipe.hsetnx(self._k("delivered", n.id), agent, t)
        gs = [n for n in items if n.type == "gd"]
        if gs:              # the cursor follows the inbox dates, so that a reminder is read once, like new guidance
            dates = [self.r.zscore(self._k("S5", "inbox", box), g.id) for g in gs for box in (agent, "*")]
            cursor = float(self.r.get(self._k("S5", "cursor", agent)) or 0)
            pipe.set(self._k("S5", "cursor", agent), max([cursor] + [d for d in dates if d is not None]))
        pipe.execute()
        if items:
            self.emit("delivered", {"agent": agent, "node": node, "items": [n.id for n in items]})

    def deliveries(self, item_id: str) -> dict[str, float]:
        return {a: float(t) for a, t in self.r.hgetall(self._k("delivered", item_id)).items()}

    def events(self) -> list[dict]:
        """Every event of the five topics and of the operational log, in time order (for the evaluation)."""
        out = []
        for name, key in [(sp, self.topic(sp)) for sp in SPACES] + [("ops", self._k("ops"))]:
            for i, f in self.r.xrange(key):
                out.append({"id": i, "stream": name, "event": f.get("event"), "t": float(f.get("t", 0)),
                            "payload": json.loads(f.get("payload") or "{}")})
        return sorted(out, key=lambda e: e["t"])

    # ------------------------------------------------------------------ export and maintenance
    def export(self) -> dict:
        return {"namespace": self.ns, "design": "pgmem-v4", "goal": self.goal(),
                "spaces": {s: [n.to_dict() for n in self.all(s)] for s in SPACES},
                "edges": self.graph.all(),
                "deliveries": {n.id: self.deliveries(n.id) for s in ("S4", "S5") for n in self.all(s)},
                "analyzer_stats": self.r.hgetall(self._k("analyzer", "stats"))}

    def reset(self) -> int:
        keys = list(self.r.scan_iter(f"{self.ns}:*"))
        return self.r.delete(*keys) if keys else 0

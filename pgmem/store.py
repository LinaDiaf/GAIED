"""
The shared persistent memory in Redis (already part of GAIED's deployment), one keyspace per namespace,
`pgmem:{namespace}:...`. Each kind of information is a topic with its own keys and its own stream, written by one
producer (pgmem/topics.py):

  results:, failures:, attempts:, claims:      written by the scientific agents' code
  diagnoses:, procedures:, guidance:, verdicts: written by the analysis agent
  campaign:goal                                 written by a human (or, without ACL, the first process started)
  activity:                                     the agents' activity: guidance deliveries, reuse, waits, retrievals
  graph:, cache:emb, lock:, compute:            shared structure: relations, embeddings, locks
  analyzer:                                     the analysis agent's own state

An entry topic keeps, for each entry: {topic}:e:{id} (written once), {topic}:merges:{id} (duplicates merged into
it), {topic}:index, {topic}:key:{key}, and {topic}:log, the stream of its writes. The layers M1-M4 stay the
vocabulary of the memory: reading a layer reads its topics (M2 = failures + attempts + diagnoses); a reader that
needs one kind reads its topic only.
"""
from __future__ import annotations

import json
import logging
from contextlib import contextmanager

import redis

from .domain import DOMAIN
from .graph import GraphStore, node_type
from .schema import CATEGORIES, Entry, Guidance, molecule_node, motif_node, now
from .topics import ENTRY_TOPICS, EVENT_TOPIC, TOPICS, topic_of_id, topics_of

log = logging.getLogger("pgmem.store")


def normalize(text: str) -> str:
    return " ".join((text or "").lower().split()).strip(" .")


def stream_order(msg_id: str) -> tuple[int, int]:
    ms, _, seq = msg_id.partition("-")
    return int(ms), int(seq or 0)


class MemoryStore:
    def __init__(self, client: redis.Redis, namespace: str = "default") -> None:
        self.r = client
        self.ns = f"pgmem:{namespace}"
        self.graph = GraphStore(client, self._k("graph"), self.exists)

    @classmethod
    def connect(cls, host: str = "localhost", port: int = 6379, namespace: str = "default",
                username: str | None = None, password: str | None = None) -> "MemoryStore":
        """A store on its own connection; username and password select an ACL user (pgmem/acl.py)."""
        return cls(redis.Redis(host=host, port=port, username=username or None, password=password or None,
                               decode_responses=True), namespace)

    def _k(self, *parts: str) -> str:
        return ":".join([self.ns, *parts])

    def log_key(self, topic: str) -> str:
        """The stream of a topic (its writes, in order)."""
        if topic not in TOPICS:
            raise ValueError(f"unknown topic {topic}")
        return self._k(topic, "log")

    @staticmethod
    def _check(topic: str, producer: str) -> None:
        if TOPICS[topic].producer != producer:
            raise PermissionError(f"{producer} cannot write the {topic} topic (producer: {TOPICS[topic].producer})")

    @contextmanager
    def _lock(self, name: str):
        lock = self.r.lock(self._k("lock", name), timeout=10, blocking_timeout=10)
        lock.acquire()
        try:
            yield
        finally:
            try:
                lock.release()
            except redis.exceptions.LockError:
                pass

    # ------------------------------------------------------------------ campaign (human)
    def set_goal(self, goal: str) -> None:
        """The campaign goal (one per namespace), written only if absent: a human before the campaign (python -m
        pgmem.goal set), or else the first process that starts. With ACL users, only the human can write it: the
        processes then only read it."""
        if not goal:
            return
        try:
            self.r.setnx(self._k("campaign", "goal"), goal)
        except redis.exceptions.NoPermissionError:
            if not self.goal():
                log.warning("no campaign goal in the memory, and this process may not write it: set it with "
                            "python -m pgmem.goal set")

    def update_goal(self, goal: str) -> None:
        """A human edit of the goal (before the campaign: the goal is fixed for a campaign)."""
        self.r.set(self._k("campaign", "goal"), goal)

    def goal(self) -> str:
        return self.r.get(self._k("campaign", "goal")) or ""

    def goal_text(self) -> str:
        """The goal as a line for the analysis agent's prompts ("" if none is recorded)."""
        return f"Campaign goal: {g}" if (g := self.goal()) else ""

    # ------------------------------------------------------------------ nodes
    def exists(self, node: str) -> bool:
        t = node_type(node)
        if t in ("m1", "m2", "m3", "m4"):
            topic = topic_of_id(node)
            return bool(topic and self.r.exists(self._k(topic, "e", node)))
        if t == "g":
            return bool(self.r.exists(self._k("guidance", "e", node)))
        return self.graph.is_entity(node)

    def molecule(self, smiles: str) -> str:
        """The node of a molecule, created with its motifs (HAS_MOTIF) the first time."""
        node = molecule_node(smiles)
        if not self.graph.is_entity(node):
            self.graph.add_entity(node)
            for m in sorted(DOMAIN.motifs(node[4:])):
                self.graph.add_entity(motif_node(m))
                self.graph.add(node, motif_node(m), "HAS_MOTIF", "domain")
        return node

    def motif(self, name: str) -> str:
        node = motif_node(name)
        self.graph.add_entity(node)
        return node

    def link(self, source: str, target: str, relation: str, by: str, origin: str = "deterministic",
             **props) -> tuple[str, bool]:
        return self.graph.add(source, target, relation, by, origin, **props)

    # ------------------------------------------------------------------ entries
    def publish(self, e: Entry, producer: str, announce: bool = True, same_as: Entry | None = None,
                **merge_info) -> tuple[str, bool]:
        """Write an entry in its topic; returns (id, merged). Only the topic's producer may write it. A duplicate
        is not written: it is merged into the existing entry (its new Flowcept references are recorded with the
        merge, the entry itself is never rewritten). `same_as`: the existing entry the producer found this one to
        be a duplicate of (a paraphrased statement, pgmem/dedup.py), merged with `merge_info` in its history. With
        `announce`, a message on the topic's stream in the same transaction; without, the producer announces the
        entry itself (emit) once it has linked it, so that a subscriber reads the entry with its relations."""
        topic = e.topic
        self._check(topic, producer)
        if same_as is not None and same_as.topic != topic:
            raise ValueError("a duplicate is merged into an entry of its own topic")
        with self._lock(f"{topic}:{e.key or normalize(e.text)[:80]}"):
            same = same_as or self._duplicate_of(e)
            pipe = self.r.pipeline()                     # MULTI/EXEC: the entry and its message, or nothing
            if same is not None:
                added = [p for p in e.prov_refs if p not in same.prov_refs]
                change = "merged paraphrase" if same_as is not None else "merged duplicate"
                pipe.rpush(self._k(topic, "merges", same.id), json.dumps(
                    {"t": now(), "by": e.author, "change": change, "prov_refs_added": added,
                     **({"text": e.text} if same_as is not None else {}), **merge_info}, default=str))
                eid, merged = same.id, True
            else:
                pipe.set(self._k(topic, "e", e.id), json.dumps(e.to_dict()), nx=True)
                pipe.zadd(self._k(topic, "index"), {e.id: e.created_at})
                if e.key:
                    pipe.sadd(self._k(topic, "key", e.key), e.id)
                eid, merged = e.id, False
            if announce:
                payload = {"entry": eid, "agent": e.author, "key": e.key, "merged": merged}
                pipe.xadd(self.log_key(topic), {"event": e.kind, "payload": json.dumps(payload, default=str),
                                                "t": str(now())})
            pipe.execute()
        return eid, merged

    def _duplicate_of(self, e: Entry) -> Entry | None:
        """M1: same molecule, quantity, value and conditions (a repeated measurement). M3: the same statement.
        M4: the same key (one procedure per failure class and motif). M2: never (each experience happened once)."""
        if e.category == "M2":
            return None
        cands = self.by_key(e.topic, e.key) if e.key else self.recent(e.topic, limit=500)
        for c in cands:
            if e.category == "M1":
                if all(c.data.get(k) == e.data.get(k) for k in ("quantity", "value", "conditions")):
                    return c
            elif e.category == "M4" or normalize(c.text) == normalize(e.text):
                return c
        return None

    def _load(self, topic: str, ids: list[str]) -> list[Entry]:
        """Entries of one topic with their merges, in the order of `ids` (missing ones skipped)."""
        if not ids:
            return []
        pipe = self.r.pipeline(transaction=False)
        for i in ids:
            pipe.get(self._k(topic, "e", i))
            pipe.lrange(self._k(topic, "merges", i), 0, -1)
        raw = pipe.execute()
        out = []
        for body, merges in zip(raw[::2], raw[1::2]):
            if not body:
                continue
            e = Entry.from_dict(json.loads(body))
            for m in map(json.loads, merges):
                e.prov_refs.extend(m.get("prov_refs_added", []))
                e.history.append(m)
            out.append(e)
        return out

    def get(self, entry_id: str) -> Entry | None:
        topic = topic_of_id(entry_id or "")
        got = self._load(topic, [entry_id]) if topic else []
        return got[0] if got else None

    def by_key(self, selector: str, key: str, kinds: tuple | None = None) -> list[Entry]:
        """Entries of a layer (M1-M4) or a topic with that exact key, newest first."""
        out = []
        for t in topics_of(selector, kinds):
            out += self._load(t, list(self.r.smembers(self._k(t, "key", key))))
        return sorted(out, key=lambda e: -e.created_at)

    def recent(self, selector: str, limit: int = 50, kinds: tuple | None = None) -> list[Entry]:
        out = []
        for t in topics_of(selector, kinds):
            out += self._load(t, self.r.zrevrange(self._k(t, "index"), 0, max(0, limit - 1)))
        return sorted(out, key=lambda e: -e.created_at)[:limit]

    def all(self, selector: str, kinds: tuple | None = None) -> list[Entry]:
        """Entries of a layer or a topic, oldest first."""
        out = []
        for t in topics_of(selector, kinds):
            out += self._load(t, self.r.zrange(self._k(t, "index"), 0, -1))
        return sorted(out, key=lambda e: e.created_at)

    def count(self, selector: str) -> int:
        return sum(int(self.r.zcard(self._k(t, "index"))) for t in topics_of(selector))

    def molecules_of(self, entry_id: str) -> list[str]:
        """Canonical SMILES of the molecules an entry is ABOUT."""
        return [e["target"][4:] for e in self.graph.outgoing(entry_id, ["ABOUT"]) if e["target"].startswith("mol:")]

    def motifs_of(self, entry_id: str) -> list[str]:
        return [e["target"][6:] for e in self.graph.outgoing(entry_id, ["ABOUT"]) if e["target"].startswith("motif:")]

    # ------------------------------------------------------------------ verdicts (analysis agent, verification.py)
    def get_verification(self, entry_id: str) -> dict | None:
        raw = self.r.hget(self._k("verdicts", "records"), entry_id)
        return json.loads(raw) if raw else None

    def set_verification(self, entry_id: str, record: dict, producer: str) -> None:
        self._check("verdicts", producer)
        self.r.hset(self._k("verdicts", "records"), entry_id, json.dumps(record, default=str))

    def all_verifications(self) -> dict[str, dict]:
        return {k: json.loads(v) for k, v in self.r.hgetall(self._k("verdicts", "records")).items()}

    # ------------------------------------------------------------------ messages that are not entries
    def emit(self, event: str, payload: dict, producer: str) -> str:
        """A message on the stream of the topic that carries this event (pgmem/topics.py, EVENT_TOPIC): an entry
        announced by its producer, proposals on attempts, the agents' activity (reuse, waits, retrievals) on
        activity."""
        topic = EVENT_TOPIC[event]
        self._check(topic, producer)
        return self.r.xadd(self.log_key(topic),
                           {"event": event, "payload": json.dumps(payload, default=str), "t": str(now())})

    def events(self, topics: tuple | None = None) -> list[tuple[str, dict]]:
        """The messages of the given topics' streams (all by default), merged in time order: (id, fields)."""
        out = []
        for t in topics or tuple(TOPICS):
            out += [(i, {**f, "topic": t}) for i, f in self.r.xrange(self.log_key(t))]
        return sorted(out, key=lambda m: stream_order(m[0]))

    # ------------------------------------------------------------------ guidance (analysis agent)
    def add_guidance(self, g: Guidance, producer: str, identity: str | None = None) -> str:
        """New guidance; `identity` (what it asks, to whom) indexes it, so that the same request is delivered again
        instead of being created twice (guidance_with)."""
        self._check("guidance", producer)
        pipe = self.r.pipeline()
        pipe.set(self._k("guidance", "e", g.id), json.dumps(g.to_dict()), nx=True)
        pipe.zadd(self._k("guidance", "index"), {g.id: g.created_at})
        if identity:
            pipe.hsetnx(self._k("guidance", "identity"), identity, g.id)
        pipe.xadd(self.log_key("guidance"), {"event": "guidance", "t": str(now()), "payload": json.dumps(
            {"guidance": g.id, "target": g.target, "problem_type": g.problem_type})})
        pipe.execute()
        return g.id

    def _guidance(self, ids: list[str]) -> list[Guidance]:
        """Guidance with its delivery log (kept by the agents in their activity topic), its current delivery round
        per agent and its reminders (kept by the analysis agent)."""
        if not ids:
            return []
        pipe = self.r.pipeline(transaction=False)
        for i in ids:
            pipe.get(self._k("guidance", "e", i))
            pipe.lrange(self._k("activity", "delivered", i), 0, -1)
            pipe.hgetall(self._k("guidance", "rounds", i))
            pipe.lrange(self._k("guidance", "reminders", i), 0, -1)
        raw = pipe.execute()
        out = []
        for body, deliveries, rounds, reminders in zip(raw[::4], raw[1::4], raw[2::4], raw[3::4]):
            if body:
                g = Guidance.from_dict(json.loads(body))
                g.delivered = [json.loads(d) for d in deliveries]
                g.rounds = {a: int(n) for a, n in rounds.items()}
                g.reminders = [json.loads(x) for x in reminders]
                out.append(g)
        return out

    def guidance_with(self, identity: str) -> Guidance | None:
        gid = self.r.hget(self._k("guidance", "identity"), identity)
        return self.get_guidance(gid) if gid else None

    def remind(self, gid: str, agent: str, reason: str, producer: str) -> int:
        """Deliver guidance again to an agent (not applied, not effective, or the problem occurred again): its
        delivery round for that agent goes up by one. Returns the new round."""
        self._check("guidance", producer)
        g = self.get_guidance(gid)
        if g is None:
            return 0
        rnd = g.round_for(agent) + 1
        pipe = self.r.pipeline()
        pipe.hset(self._k("guidance", "rounds", gid), agent, rnd)
        pipe.rpush(self._k("guidance", "reminders", gid), json.dumps({"agent": agent, "round": rnd,
                                                                       "reason": reason, "t": now()}))
        pipe.xadd(self.log_key("guidance"), {"event": "guidance_reminder", "t": str(now()), "payload": json.dumps(
            {"guidance": gid, "agent": agent, "round": rnd, "reason": reason})})
        pipe.execute()
        return rnd

    def get_guidance(self, gid: str) -> Guidance | None:
        got = self._guidance([gid])
        return got[0] if got else None

    def all_guidance(self) -> list[Guidance]:
        return self._guidance(self.r.zrange(self._k("guidance", "index"), 0, -1))

    def pending_guidance(self, agent: str) -> list[Guidance]:
        """Guidance for this agent not yet delivered in its current round (a reminder opens a new round)."""
        return [g for g in self.all_guidance()
                if g.target in ("*", agent) and not g.deliveries(agent, g.round_for(agent))]

    def mark_delivered(self, gid: str, agent: str, node: str) -> None:
        """The delivery of guidance to an agent, in its current round: written by the agent, in its activity (the
        guidance itself, written by the analysis agent, is not changed)."""
        g = self.get_guidance(gid)
        if g is None:
            return
        rnd = g.round_for(agent)
        if g.deliveries(agent, rnd):
            return
        pipe = self.r.pipeline()
        pipe.rpush(self._k("activity", "delivered", gid), json.dumps({"agent": agent, "node": node, "t": now(),
                                                                       "round": rnd}))
        pipe.execute()
        self.emit("guidance_delivered", {"guidance": gid, "agent": agent, "node": node, "round": rnd}, "agent")

    # ------------------------------------------------------------------ maintenance
    def topic_sizes(self) -> dict[str, int]:
        sizes = {t: self.count(t) for t in ENTRY_TOPICS}
        sizes["guidance"] = int(self.r.zcard(self._k("guidance", "index")))
        sizes["verdicts"] = int(self.r.hlen(self._k("verdicts", "records")))
        return sizes

    def export(self) -> dict:
        return {"namespace": self.ns,
                "goal": self.goal(),
                "topics": self.topic_sizes(),
                "entries": {c: [e.to_dict() for e in self.all(c)] for c in CATEGORIES},
                "edges": self.graph.all(),
                "guidance": [g.to_dict() for g in self.all_guidance()],
                "verification": self.all_verifications(),
                "analyzer_stats": self.r.hgetall(self._k("analyzer", "stats"))}

    def reset(self) -> int:
        keys = list(self.r.scan_iter(f"{self.ns}:*"))
        return self.r.delete(*keys) if keys else 0

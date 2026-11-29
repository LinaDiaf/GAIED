"""
Hybrid retrieval from one space of the memory, for the sections added to the agents' prompts (scheduled, routed by
node: pgmem/agent_client.py) and for the questions they ask themselves (query_memory, on demand, every space).

A query is the current task: its text, the entities it is about (named in the text, the agent's seed and recent
proposals) and the failure classes the agent met recently. Three channels rank the candidate nodes of a space, each
on its own:
  bm25      keyword search (BM25) over the nodes' words: exact identifiers, names, error classes
  semantic  embeddings (pgmem/embeddings.py), on the natural-language nodes (claims, facts, procedures)
  graph     the graph around the task's entities: nodes ABOUT one of them (distance 1), ABOUT one of their features
            (2), ABOUT another entity with one of their features (3)
The rankings are fused by Reciprocal Rank Fusion (score = sum over channels of 1 / (RRF_K + rank)): no weights to
tune. No channel depends on the domain: what the graph knows of it (entities, features) comes from pgmem/domain.py.

Retrieval is followed by completion: each node is shown with what the other spaces say about it (describe()): an
observation with the analysis agent's flag, a failure with its proposed explanation, a claim with its latest
verdict, a fact with its support and whether it was retracted, a procedure with its record.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .domain import DOMAIN
from .embeddings import Embedder, cosine
from .schema import Node, entity_node, feature_node
from .store import MemoryStore

CHANNELS = ("bm25", "semantic", "graph")
RRF_K = 60                      # the usual constant of Reciprocal Rank Fusion
CHANNEL_DEPTH = 20              # nodes each channel contributes to the fusion
SEMANTIC_TYPES = ("clm", "fact", "proc", "jdg")
_WORD = re.compile(r"[A-Za-z0-9_\-\[\]()=#@+\\/.]+")


def words(text: str) -> list[str]:
    return [t.lower() for t in _WORD.findall(text or "") if len(t) > 1]


@dataclass
class Query:
    text: str = ""
    entities: list[str] = field(default_factory=list)
    failure_classes: set[str] = field(default_factory=set)

    @property
    def features(self) -> set[str]:
        return set().union(*(DOMAIN.features(x) for x in self.entities)) if self.entities else set()


def build_query(text: str = "", entities: list[str] | None = None, failure_classes: set[str] | None = None) -> Query:
    found: list[str] = []
    for x in list(entities or []) + DOMAIN.entities_in(text):
        k = DOMAIN.canonical(x)
        if k and DOMAIN.valid(k) and k not in found:
            found.append(k)
    return Query(text=text, entities=found[:20], failure_classes=set(failure_classes or ()))


def _document(n: Node) -> str:
    d = n.data
    extra = [d.get(k, "") for k in ("scope", "trigger", "actions", "failure_class", "rule", "uncertainty")]
    return " ".join([n.text, n.key] + [str(x) for x in extra if x])


# ---------------------------------------------------------------------------------------------- channels
def bm25(q: Query, cands: list[Node], k1: float = 1.5, b: float = 0.75) -> list[str]:
    terms = set(words(q.text)) | {x.lower() for x in q.entities}
    if not terms or not cands:
        return []
    docs = {n.id: words(_document(n)) for n in cands}
    avg = sum(len(d) for d in docs.values()) / len(docs) or 1.0
    df = Counter(t for d in docs.values() for t in set(d))
    total, scores = len(docs), {}
    for i, d in docs.items():
        tf, s = Counter(d), 0.0
        for t in terms & set(d):
            idf = math.log(1 + (total - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
        if s > 0:
            scores[i] = s
    return sorted(scores, key=lambda i: -scores[i])


def semantic(q: Query, cands: list[Node], emb: Embedder) -> list[str]:
    texts = [n for n in cands if n.type in SEMANTIC_TYPES]
    qv = emb.query(q.text) if texts else None
    if qv is None:
        return []
    scores = {i: cosine(qv, v) for i, v in emb.entries(texts).items()}
    return sorted((i for i in scores if scores[i] > 0), key=lambda i: -scores[i])


def graph_neighborhood(q: Query, cands: list[Node], store: MemoryStore) -> list[str]:
    g, ids, dist = store.graph, {n.id for n in cands}, {}

    def reach(node: str, d: int) -> None:
        for edge in g.incoming(node, ["ABOUT"]):
            if edge["source"] in ids and edge["source"] not in dist:
                dist[edge["source"]] = d
    for x in q.entities:
        reach(entity_node(x), 1)
    for f in q.features:
        reach(feature_node(f), 2)
    own = {entity_node(x) for x in q.entities}
    for f in q.features:
        for edge in g.incoming(feature_node(f), ["HAS_FEATURE"])[:50]:
            if edge["source"] not in own:
                reach(edge["source"], 3)
    created = {n.id: n.created_at for n in cands}
    return sorted(dist, key=lambda i: (dist[i], -created[i]))


def retrieve(store: MemoryStore, space: str, q: Query, limit: int, channels: tuple, emb: Embedder | None = None,
             types: tuple | None = None, keep=None, scan: int = 500) -> list[tuple[Node, float, dict]]:
    """The `limit` best nodes of a space for the query: (node, fused score, rank in each channel)."""
    cands = [n for n in store.recent(space, scan, types) if keep is None or keep(n)]
    if not cands:
        return []
    rankings = {}
    if "bm25" in channels:
        rankings["bm25"] = bm25(q, cands)
    if "semantic" in channels and emb is not None:
        rankings["semantic"] = semantic(q, cands, emb)
    if "graph" in channels:
        rankings["graph"] = graph_neighborhood(q, cands, store)
    fused: dict[str, float] = {}
    ranks: dict[str, dict] = {}
    for ch, ranking in rankings.items():
        for r, i in enumerate(ranking[:CHANNEL_DEPTH], 1):
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r)
            ranks.setdefault(i, {})[ch] = r
    by_id = {n.id: n for n in cands}
    best = sorted(fused, key=lambda i: (-fused[i], -by_id[i].created_at))[:limit]
    return [(by_id[i], fused[i], ranks[i]) for i in best]


# ---------------------------------------------------------------------------------------------- reading S4
def retracted(store: MemoryStore, node_id: str) -> Node | None:
    """The retraction of a fact or procedure, if any."""
    for e in store.graph.incoming(node_id, ["JUDGES"]):
        j = store.get(e["source"])
        if j is not None and j.kind == "retraction":
            return j
    return None


def active(store: MemoryStore, n: Node) -> bool:
    return retracted(store, n.id) is None


def applicable(proc: Node, q: Query, store: MemoryStore) -> str | None:
    """Why a procedure applies to the current task, or None: its feature is carried by the task's entities, or (a
    procedure for a failure class on any entity) the agent met that class recently."""
    if not active(store, proc):
        return None
    f = proc.data.get("feature")
    if f is None:
        fc = proc.data.get("failure_class")
        return f"{fc} failures occurred recently" if fc in q.failure_classes else None
    if f in q.features:
        return f"it is about {DOMAIN.with_feature(f)}, like the {DOMAIN.entities} at hand"
    return None


def record(store: MemoryStore, item_id: str) -> dict:
    """What the assessments of a procedure or guidance found: judged, applied, effective, not effective."""
    out = Counter()
    for e in store.graph.incoming(item_id, ["JUDGES"]):
        j = store.get(e["source"])
        if j is not None and j.kind == "assessment":
            out["judged"] += 1
            out["applied"] += j.data.get("applied") is True
            out["effective"] += j.data.get("effective") is True
            out["not_effective"] += j.data.get("effective") is False
    return dict(out)


# ---------------------------------------------------------------------------------------------- completion
def task_of(n: Node) -> str | None:
    return next((r.get("task_id") for r in n.prov if r.get("task_id")), None)


def flag_of(store: MemoryStore, obs: Node) -> str | None:
    """Why an observation is not reliable, if it is not: its own conditions (read by the domain), or a flag of the
    analysis agent (a data-quality or anomaly judgment)."""
    if obs.kind == "value":
        issues = DOMAIN.data_quality_issues(obs.data.get("value"), obs.data.get("conditions", {}))
        if issues:
            return "; ".join(issues)
    jid = store.r.hget(store._k("analyzer", "flagged"), obs.id)
    j = store.get(jid) if jid else None
    return (j.data.get("reason") or j.text) if j is not None else None


def attempt_outcome(store: MemoryStore, att: Node) -> dict:
    """What an iteration gave, read from the observations it RAN (S1), never stored in S2."""
    obs = store.get_many(e["target"] for e in store.graph.outgoing(att.id, ["RAN"]))
    vals = [o.data["value"] for o in obs if o.kind == "value" and flag_of(store, o) is None]
    return {"computed": len(obs), "failed": sum(1 for o in obs if o.kind == "failed"), "values": vals}


def describe(store: MemoryStore, n: Node) -> str:
    """One line for a node, completed with what the other spaces say about it."""
    from .verification import latest_verdict
    if n.type == "obs":
        if n.kind == "failed":
            expl = [store.get(e["source"]) for e in store.graph.incoming(n.id, ["EXPLAINS"])]
            expl = [x for x in expl if x is not None and x.type == "jdg"]
            return n.text + (f" (proposed explanation: {expl[-1].data.get('explanation', expl[-1].text)})"
                             if expl else "")
        why = flag_of(store, n)
        return n.text + (f" (WARNING, unreliable: {why})" if why else "")
    if n.type == "att":
        out = attempt_outcome(store, n)
        best = max(out["values"], default=None, key=lambda v: v)
        return (f"{n.text}, {out['computed']} computed, {out['failed']} failed"
                + (f", best {best:.4g} {DOMAIN.unit}".rstrip() if best is not None else ""))
    if n.type == "clm":
        v = latest_verdict(store, n.id)
        verdict = f"verdict: {v.data['verdict']} ({v.data['reason']})" if v else "not checked yet"
        return (f"{n.text} [{n.author}, declared {n.data['epistemic_status']}; {verdict}"
                + (f"; uncertain: {n.data['uncertainty']}" if n.data.get("uncertainty") else "") + "]")
    if n.type == "fact":
        r = retracted(store, n.id)
        return n.text + (f" [RETRACTED: {r.text}]" if r else f" [{n.data.get('support', '')}]")
    if n.type == "proc":
        rec = record(store, n.id)
        d = n.data
        return (f"{n.text} When: {d['trigger']}. Do: {d['actions']}. Limits: {d['limitations']}. (record: "
                f"applied {rec.get('applied', 0)} of {rec.get('judged', 0)}, effective {rec.get('effective', 0)}, "
                f"not effective {rec.get('not_effective', 0)})")
    if n.type == "jdg":
        return f"{n.text} [{n.kind}, {n.data['epistemic_status']}]"
    return n.text

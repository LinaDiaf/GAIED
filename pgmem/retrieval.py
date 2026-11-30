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

Retrieval is reliability-gated: relevance ranks, reliability gates. A node the judgment layer invalidated (an
observation flagged as unreliable, a lesson the results contradict or cannot support, a withdrawn fact or procedure)
is not shown, rather than shown with a warning: an LLM is easily distracted by context it should not use. Completion
then shows each node with what the other spaces say about it only where the agent has something to do with it
(describe()): a failure with its proposed explanation, a lesson with the word of its verdict (and the reason, to the
author of a contradicted one), an episode as context -> decision -> outcome -> lessons, a fact with its support, a
procedure with its record. Episodes of the team are found through the graph (related_episodes): the
episodes that RAN an observation of the task's entities or of entities with their features.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .domain import DOMAIN
from .embeddings import Embedder, cosine
from .goal import score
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
             types: tuple | None = None, keep=None, scan: int = 500, gated: list | None = None, gate: bool = True) \
        -> list[tuple[Node, float, dict]]:
    """The `limit` best nodes of a space for the query: (node, fused score, rank in each channel). Relevance ranks,
    reliability gates: a node the judgment layer invalidated (reliable() is False) is not shown; the ids of those that
    would have been are appended to `gated`. gate=False (ablation): relevance only."""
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
    out = []
    for i in sorted(fused, key=lambda i: (-fused[i], -by_id[i].created_at)):
        if len(out) >= limit:
            break
        if not gate or reliable(store, by_id[i]):
            out.append((by_id[i], fused[i], ranks[i]))
        elif gated is not None:
            gated.append(i)
    return out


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


def reliable(store: MemoryStore, n: Node) -> bool:
    """Whether a node may be shown to the agents (reliability-gated retrieval): not an observation flagged as
    unreliable, not a lesson the results contradict or cannot support (checked and inconclusive), not a withdrawn
    fact or procedure. A lesson not checked yet, or of a form that cannot be checked, is shown as not verified."""
    from .verification import latest_verdict
    if n.type == "obs":
        return n.kind == "failed" or flag_of(store, n) is None
    if n.type == "clm":
        v = latest_verdict(store, n.id)
        return v is None or v.data["verdict"] == "supported" or not v.data.get("checkable")
    if n.type in ("fact", "proc"):
        return active(store, n)
    return True


def episode_outcome(store: MemoryStore, ep: Node) -> dict:
    """What an episode gave, read from the observations it RAN (S1), never stored in S2: what was computed or
    reused, what failed, the reliable values of its own computations, and whether its best value improved on the
    agent's best before it."""
    edges = store.graph.outgoing(ep.id, ["RAN"])
    reused = {e["target"] for e in edges if e["props"].get("reused")}
    obs = store.get_many(e["target"] for e in edges)
    vals = [o.data["value"] for o in obs if o.kind == "value" and o.id not in reused and flag_of(store, o) is None]
    before = [o.data["value"] for p in store.by_key("S2", ep.author) if p.type == "att" and p.created_at < ep.created_at
              for o in store.get_many(e["target"] for e in store.graph.outgoing(p.id, ["RAN"]))
              if o.kind == "value" and flag_of(store, o) is None]
    best, prior = (max(vals, key=score) if vals else None), (max(before, key=score) if before else None)
    return {"computed": len(obs) - len(reused), "reused": len(reused),
            "failed": sum(1 for o in obs if o.kind == "failed"), "values": vals, "best": best,
            "improved": None if best is None else (prior is None or score(best) > score(prior)),
            "keys": [o.key for o in obs], "observations": obs, "reused_ids": reused}


def related_episodes(store: MemoryStore, q: Query, exclude_agent: str, limit: int) -> list[Node]:
    """Episodes of the other agents about the task's entities: those that RAN an observation of one of them
    (distance 1), of an entity with one of their features (2). Most recent first within a distance."""
    g, dist = store.graph, {}

    def through(entity_node_id: str, d: int) -> None:
        for e in g.incoming(entity_node_id, ["ABOUT"]):
            if not e["source"].startswith("obs:"):
                continue
            for r in g.incoming(e["source"], ["RAN"]):
                dist.setdefault(r["source"], d)
    for x in q.entities:
        through(entity_node(x), 1)
    for f in q.features:
        for e in g.incoming(feature_node(f), ["HAS_FEATURE"])[:50]:
            through(e["source"], 2)
    eps = [n for n in store.get_many(dist) if n.author != exclude_agent]
    return sorted(eps, key=lambda n: (dist[n.id], -n.created_at))[:limit]


def _verdict(store: MemoryStore, c: Node, own: bool) -> str:
    """The verdict of a lesson in a few words; its reason only for the author of a contradicted lesson, who has to
    revise it."""
    from .verification import latest_verdict
    v = latest_verdict(store, c.id)
    if v is None or not v.data.get("checkable"):
        return "not verified"
    if own and v.data["verdict"] == "contradicted":
        return f"contradicted by the results: {v.data['reason']}"
    return v.data["verdict"]


def _episode(store: MemoryStore, ep: Node, viewer: str | None, gate: bool = True) -> str:
    """An episode as context -> decision -> outcome -> lessons (for another agent, only its reliable lessons)."""
    out = episode_outcome(store, ep)
    told = [store.get(e["target"]) for e in store.graph.outgoing(ep.id, ["INFORMED_BY"])]
    told = [t.text[:90] for t in told if t is not None]
    def shown(o: Node) -> str:
        if o.kind == "failed":
            return f"{o.key} (failed)"
        bad = gate and own and flag_of(store, o)     # the agent's own result, judged unreliable: it must know
        return f"{o.key} ({o.data['value']:.4g}" + (", unreliable)" if bad else ")")
    own = viewer == ep.author
    ran = [("reused " if o.id in out["reused_ids"] else "") + shown(o) for o in out["observations"]]
    lessons = []
    for e in store.graph.incoming(ep.id, ["STATED_IN"]):
        c = store.get(e["source"])
        if c is not None and (own or not gate or reliable(store, c)):
            lessons.append(f"\"{c.text[:120]}\" ({_verdict(store, c, own)})")
    result = ("no reliable value" if out["best"] is None else
              f"best {out['best']:.4g} {DOMAIN.unit}".rstrip() + (", improved its best" if out["improved"]
                                                                   else ", did not improve its best"))
    return (f"{ep.text}: " + (f"after receiving {'; '.join(told)}, " if told else "")
            + f"proposed {', '.join(ran) or 'nothing'} -> {result}"
            + (f"; lessons: {'; '.join(lessons)}" if lessons else ""))


def describe(store: MemoryStore, n: Node, viewer: str | None = None, gate: bool = True) -> str:
    """One line for a node, as an agent (`viewer`) sees it: completed with what the other spaces say about it only
    where the agent has something to do with it (its own contradicted lessons, the explanation of a failure).
    gate=False (ablation): no reliability mark on a result."""
    if n.type == "obs":
        if n.kind == "failed":
            expl = [store.get(e["source"]) for e in store.graph.incoming(n.id, ["EXPLAINS"])]
            expl = [x for x in expl if x is not None and x.type == "jdg"]
            return n.text + (f" (proposed explanation: {expl[-1].data.get('explanation', expl[-1].text)})"
                             if expl else "")
        why = flag_of(store, n) if gate else None
        return n.text + (f" (WARNING, unreliable: {why})" if why else "")
    if n.type == "att":
        return _episode(store, n, viewer, gate)
    if n.type == "clm":
        return (f"{n.text} [{n.author}, declared {n.data['epistemic_status']}; "
                f"{_verdict(store, n, n.author == viewer)}]")
    if n.type == "fact":
        return n.text + (f" [verified on {n.data['n']} results per group]" if n.data.get("n")
                         else f" [{n.data.get('support', '')}]")
    if n.type == "proc":
        rec = record(store, n.id)
        d = n.data
        return (f"{n.text} When: {d['trigger']}. Do: {d['actions']}. Limits: {d['limitations']}. (record: "
                f"applied {rec.get('applied', 0)} of {rec.get('judged', 0)}, effective {rec.get('effective', 0)}, "
                f"not effective {rec.get('not_effective', 0)})")
    if n.type == "jdg":
        return f"{n.text} [{n.kind}, {n.data['epistemic_status']}]"
    return n.text

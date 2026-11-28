"""
The topics of the shared memory: one per kind of information, physically separate in Redis, each written by one
producer only. The memory keeps its four layers (M1-M4: what a piece of information is about); a topic says where it
is stored, who may write it and how far it can be trusted (its legitimacy).

  topic        layer  holds                                   producer   nature          lifecycle
  results      M1     measured values                         agent      fact            append-only, never changed
  failures     M2     failed computations                     agent      fact            append-only, never changed
  attempts     M2     an agent's iterations and proposals     agent      account         append-only
  claims       M3     the agents' statements (LLM)            agent      statement       verdict computed apart
  diagnoses    M2     the analysis agent's readings           analyzer   interpretation  one per rule and key
  procedures   M4     reusable procedures                     analyzer   instruction     one per failure class/motif
  guidance     -      messages to the agents                  analyzer   instruction     delivered again when not applied or not effective
  verdicts     -      verdicts of claims and diagnoses        analyzer   computed check  recomputed on new results
  campaign     -      the campaign goal                       human      mandate         set before the campaign
  activity     -      deliveries, reuse, waits, retrievals    agent      account         append-only

"agent" is the code of a scientific agent (GAIED's workflow and its xTB tool: an agent's LLM never writes a result
or a failure, the code does from the computation's output); "analyzer" the analysis agent; "human" the person who
prepares the campaign. Shared structure, written by both agents and analyzer: the graph of relations between nodes
(graph), the embedding cache (cache), short locks (lock), the per-molecule computation lock (compute); the analysis
agent's own state (analyzer).

Keys, namespace pgmem:{ns}:
  {topic}:e:{id}       an entry, written once (SET NX): an entry topic never rewrites an entry
  {topic}:merges:{id}  merges of duplicates into the entry (list): Flowcept references added, by whom, when
  {topic}:index        sorted set of the topic's ids by creation time
  {topic}:key:{key}    ids of the topic with that exact key (molecule, agent, rule key...)
  {topic}:log          the topic's stream: one message per write, read by consumer groups (the analysis agent
                       subscribes to results, failures, attempts and claims)

Enforcement: in code, MemoryStore.publish() refuses a producer that is not the topic's own; in Redis, ACL users
(pgmem/acl.py) give each producer write access to its own topics only.
"""
from __future__ import annotations

from dataclasses import dataclass

PRODUCERS = ("agent", "analyzer", "human")


@dataclass(frozen=True)
class Topic:
    name: str
    producer: str
    nature: str
    lifecycle: str
    layer: str | None = None         # M1-M4 for the topics that hold entries
    kind: str | None = None          # the entry kind it holds


TOPICS: dict[str, Topic] = {t.name: t for t in (
    Topic("results", "agent", "fact", "append-only, never changed", "M1", "result"),
    Topic("failures", "agent", "fact", "append-only, never changed", "M2", "failure"),
    Topic("attempts", "agent", "account", "append-only", "M2", "attempt"),
    Topic("claims", "agent", "statement", "revisable: the verdict is computed apart", "M3", "knowledge"),
    Topic("diagnoses", "analyzer", "interpretation", "one per rule and key, evidence added", "M2", "diagnosis"),
    Topic("procedures", "analyzer", "instruction", "one per failure class and motif", "M4", "procedure"),
    Topic("guidance", "analyzer", "instruction", "one per request; delivered again while not applied or not effective"),
    Topic("verdicts", "analyzer", "computed check", "recomputed when new results arrive"),
    Topic("campaign", "human", "mandate", "set before the campaign"),
    Topic("activity", "agent", "account", "append-only"),
)}

ENTRY_TOPICS = tuple(t.name for t in TOPICS.values() if t.kind)
LAYERS = ("M1", "M2", "M3", "M4")
TOPIC_OF_KIND = {t.kind: t.name for t in TOPICS.values() if t.kind}
SHARED = ("graph", "cache", "lock")              # written by agents and analyzer alike
AGENT_ONLY = ("compute",)                         # the per-molecule computation lock
ANALYZER_ONLY = ("analyzer",)                     # the analysis agent's own state (consumer groups' bookkeeping...)

# events (stream messages), by the topic whose stream carries them
EVENT_TOPIC = {
    "result": "results", "failure": "failures", "attempt": "attempts", "proposals": "attempts",
    "knowledge": "claims", "diagnosis": "diagnoses", "procedure": "procedures", "guidance": "guidance",
    "guidance_reminder": "guidance",
    "reused": "activity", "waited": "activity", "context": "activity", "memory_query": "activity",
    "guidance_delivered": "activity",
}
# what the analysis agent subscribes to (it never reads the activity of the agents as events)
ANALYZER_READS = ("results", "failures", "attempts", "claims")


def topics_of(selector: str, kinds: tuple | None = None) -> tuple[str, ...]:
    """The entry topics of a layer (M1-M4) or a topic name, restricted to some entry kinds."""
    if selector in TOPICS:
        names = (selector,)
    elif selector in LAYERS:
        names = tuple(t for t in ENTRY_TOPICS if TOPICS[t].layer == selector)
    else:
        raise ValueError(f"unknown layer or topic {selector!r}")
    return tuple(n for n in names if kinds is None or TOPICS[n].kind in kinds)


def topic_of_id(entry_id: str) -> str | None:
    """Entry ids carry their topic: m2:failures:3fa2..."""
    parts = entry_id.split(":")
    return parts[1] if len(parts) == 3 and parts[1] in ENTRY_TOPICS else None


def writable(producer: str) -> tuple[str, ...]:
    """Key families a producer may write (relative to pgmem:{ns}:)."""
    own = tuple(t.name for t in TOPICS.values() if t.producer == producer)
    if producer == "agent":
        return own + SHARED + AGENT_ONLY
    if producer == "analyzer":
        return own + SHARED + ANALYZER_ONLY
    return own

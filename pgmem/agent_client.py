"""
What a scientific agent does with the shared memory, at the integration points of its workflow. The agent never
touches the graph: it calls these methods, and the code creates the nodes and edges. It writes two spaces only: S1
through the code of its tool (an observation per computation) and S2 for itself (its episodes and lessons).

  experiment selection  explored(): what the team already computed or saw fail (S1); the query_memory tool the
                        agent may call itself (answer(), every space); claim_or_wait(): an existing result, or the
                        per-entity lock
  execution             record_result() / record_failure() -> one observation (S1) ABOUT its entity
  conclusion            record_conclusion(): the iteration's episode (S2): INFORMED_BY what the agent had received
                        when it decided, RAN the observations of its decision (computed or reused), with a reference
                        to its conclude call in Flowcept; and the lessons it drew (S2 claims, STATED_IN the episode,
                        ABOUT the entities and features they name, SUPPORTED_BY the results they cite: origin llm)
  planning, critique,   context(node): a section per space the node needs (routing), retrieved by
  revision              pgmem/retrieval.py and completed with what the other spaces say about each node

Routing:
  plan      S4 established knowledge and procedures that apply, S1 best results and results related to the task
  critique  S2 the agent's own recent episodes and its lessons with their S3 verdicts, S2 related episodes and
            lessons of the team, S1 related failures
  update    S5 the guidance received, S4 procedures that apply and established knowledge, S1 best results
GAIED runs `plan` once; `update` re-plans every later iteration, so it also receives the team's best results.

Modes (Config.mode): basic = observations shared and the lock (a plain shared cache); full = the whole memory. Every
call is a few Redis operations; none waits for the analysis agent.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import re
import time
import uuid

from . import retrieval
from .config import Config
from .domain import DOMAIN
from .embeddings import Embedder
from .goal import ranked
from .schema import CODE, EPISTEMIC_STATUS, Node, claim, episode, observation
from .store import MemoryStore

log = logging.getLogger("pgmem.agent")

# agent and LangGraph node being executed (written into the provenance of each LLM call)
CURRENT_NODE: contextvars.ContextVar[str | None] = contextvars.ContextVar("pgmem_node", default=None)
CURRENT_AGENT: contextvars.ContextVar[str | None] = contextvars.ContextVar("pgmem_agent", default=None)

BEST = 3                                       # best results shown for reference

KNOWLEDGE_INSTRUCTION = f"""

After your conclusions, add a section that starts with the line KNOWLEDGE and contains ONLY a JSON list. One item per
scientific statement you can make from the results (at most 5):
{{"statement": "...", "epistemic_status": "observation|hypothesis|explanation", "scope": "where it applies",
 "supporting": ["{DOMAIN.notation}", ...], "uncertainty": "what is uncertain"}}
"supporting" lists the {DOMAIN.entities} whose results support the statement (only {DOMAIN.entities} from the results).
"observation": what the measured values directly show; "hypothesis": a conjecture to be tested; "explanation": a
proposed reason for results already seen."""

_BLOCK = re.compile(r"\n?\s*\**KNOWLEDGE\**\s*:?\s*\n?", re.I)
# the sections each node reads: S4 knowledge and procedures, S1 best and related results, S2 own and team, S1 failures,
# S5 guidance
ROUTES = {"plan": ("S4k", "S4p", "S1b", "S1r"), "critique": ("S2own", "S2episodes", "S2team", "S1f"),
          "update": ("S5", "S4p", "S4k", "S1b")}


def from_env(agent_name: str) -> "MemoryClient | None":
    """The agent's memory client; writes the campaign goal into the memory if it has none (for the analysis agent:
    the agents keep receiving their goal from GAIED's own prompt)."""
    cfg = Config.from_env()
    if not cfg.enabled:
        return None
    store = MemoryStore.connect(cfg.redis_host, cfg.redis_port, cfg.namespace)
    store.set_goal(cfg.goal)
    return MemoryClient(store, cfg, agent_name)



def _reminder(rnd: int) -> str:
    """The lead of guidance delivered again: the problem it addresses is still there."""
    return f"REMINDER (given {rnd} times, still relevant): " if rnd > 1 else ""

class MemoryClient:
    def __init__(self, store: MemoryStore, cfg: Config, agent: str) -> None:
        self.s, self.cfg, self.agent = store, cfg, agent
        self.emb = Embedder(store, cfg.embed_model, cfg.embed_url)
        self.seed = DOMAIN.seed_of(agent)        # the entity the agent starts from, if the domain knows it
        self.iteration = 0
        self._ran: list[str] = []               # this iteration: observations computed
        self._reused: list[str] = []            # this iteration: observations reused
        self._received: list[tuple[str, float]] = []   # guidance, facts, procedures received, not yet in an episode
        self._proposals: list[str] = []
        self._proposed_at: float | None = None
        self._gated: list[str] = []             # nodes left out of the last context for their reliability
        self._recent_proposals: list[str] = []
        self._recent_failure_classes: set[str] = set()

    # ------------------------------------------------------------------ experiment selection (S1)
    def _observations(self, kind: str) -> list[Node]:
        return [o for o in self.s.all("S1") if o.kind == kind]

    def explored(self) -> str:
        """Team-wide list of computed (and, with the structured memory, failed) entities, for tool calling."""
        measured = [f"{o.key} ({o.data['value']:.4g} {o.data['unit']})".replace(" )", ")")
                    for o in self._observations("value")]
        what = DOMAIN.entities.capitalize()
        out = (f"\n{what} already computed by the team (do not repeat): " + ", ".join(measured)) if measured else ""
        if self.cfg.full:
            failed = sorted({o.key for o in self._observations("failed")})
            if failed:
                out += f"\n{what} whose computation failed (do not repeat): " + ", ".join(failed)
        return out

    def lookup(self, x: str, conditions: dict) -> float | None:
        """An existing value for the same entity under the same conditions, if any (a reuse, not a new
        observation)."""
        key = DOMAIN.canonical(x)
        for o in self.s.by_key("S1", key):
            c = o.data.get("conditions", {})
            if o.kind == "value" and all(c.get(k) == v for k, v in conditions.items()):
                self.s.emit("reused", {"node": o.id, "agent": self.agent, "key": key})
                self._reused.append(o.id)
                return float(o.data["value"])
        return None

    # ------------------------------------------------------------------ coordination (lock per entity)
    _RELEASE = "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) else return 0 end"

    def _claim_key(self, key: str) -> str:
        return self.s._k("lock", key)

    async def claim_or_wait(self, x: str, conditions: dict, poll_s: float = 1.0) -> tuple[float | None, str | None]:
        """Before computing: (value, None) when the result exists or arrives while another computation of the same
        entity runs; (None, token) when this call holds the lock and must compute, then call release(); a failure
        of the computation it waited for is raised as is."""
        value = self.lookup(x, conditions)
        if value is not None:
            return value, None
        key, token, t0, waited = DOMAIN.canonical(x), uuid.uuid4().hex, time.time(), False
        while True:
            if waited:            # another call holds the lock: did its result or failure arrive?
                await asyncio.sleep(poll_s)
                value = self.lookup(x, conditions)
                if value is not None:
                    self._waited(key, t0, "result")
                    return value, None
                failed = [o for o in self.s.by_key("S1", key) if o.kind == "failed" and o.created_at >= t0]
                if failed:
                    self._waited(key, t0, "failure")
                    raise RuntimeError(f"{failed[0].data['error'] or 'computation failed'} (computed by another call)")
            if self.s.r.set(self._claim_key(key), f"{self.agent}|{token}", nx=True, ex=self.cfg.claim_ttl_s):
                value = None if waited else self.lookup(x, conditions)   # finished just before the lock
                if value is not None:
                    self.release(x, token)
                    return value, None
                if waited:        # the lock expired or was released without a stored result
                    self._waited(key, t0, "computes")
                return None, token
            waited = True

    def release(self, x: str, token: str | None) -> None:
        if token:
            self.s.r.eval(self._RELEASE, 1, self._claim_key(DOMAIN.canonical(x)), f"{self.agent}|{token}")

    def _waited(self, key: str, t0: float, outcome: str) -> None:
        self.s.emit("waited", {"agent": self.agent, "key": key, "seconds": round(time.time() - t0, 1),
                               "outcome": outcome})

    def record_proposals(self, proposed: list[str]) -> None:
        """What the agent decides to compute (its episode RAN them; logged for the evaluation)."""
        keys = [DOMAIN.canonical(x) for x in proposed]
        self._proposals, self._proposed_at = keys, time.time()
        if keys:
            self._recent_proposals = (keys + self._recent_proposals)[:20]
        self.s.emit("proposals", {"agent": self.agent, "iteration": self.iteration, "keys": keys})

    # ------------------------------------------------------------------ execution (S1, written by the tool's code)
    def _observe(self, x: str, value: float | None, fclass: str | None, error: str, conditions: dict,
                 task_id: str | None, workflow_id: str | None, campaign_id: str | None) -> str:
        key = DOMAIN.canonical(x)
        prov = {k: v for k, v in {"task_id": task_id, "workflow_id": workflow_id, "campaign_id": campaign_id,
                                  "subtype": "parsl_task", "activity_id": DOMAIN.computation}.items() if v}
        oid, merged = self.s.add_observation(observation(key, x, value, fclass, error, conditions, self.agent,
                                                         self.iteration, prov, campaign_id))
        if not merged and DOMAIN.valid(key):
            self.s.link(oid, self.s.entity(key), "ABOUT", CODE)
        self._ran.append(oid)
        return oid

    def record_result(self, x: str, value: float, conditions: dict, task_id: str | None,
                      workflow_id: str | None, campaign_id: str | None) -> str:
        return self._observe(x, float(value), None, "", conditions, task_id, workflow_id, campaign_id)

    def record_failure(self, x: str, error: str, task_id: str | None, workflow_id: str | None,
                       campaign_id: str | None) -> str | None:
        if not self.cfg.full:
            return None
        fclass = DOMAIN.failure_class(error)
        self._recent_failure_classes.add(fclass)
        return self._observe(x, None, fclass, str(error), {}, task_id, workflow_id, campaign_id)

    # ------------------------------------------------------------------ conclusion (S2, written by the agent)
    def conclude_instruction(self) -> str:
        return KNOWLEDGE_INSTRUCTION if self.cfg.full else ""

    def record_conclusion(self, text: str, prov: dict | None) -> str:
        """Store this iteration's episode and the lessons the agent drew from it (S2); return the conclusions without
        the KNOWLEDGE block, as the workflow continues with them. `prov` is the Flowcept record of the conclude call.
        The episode is announced on its topic once its relations and lessons are written."""
        if not self.cfg.full:
            return text
        body, items = split_knowledge(text)
        prov_refs = [prov] if prov else []
        e = episode(self.agent, self.iteration, self._proposed_at, prov_refs, self.cfg.campaign_id)
        self.s.add(e, publish=False)
        t = self._proposed_at if self._proposed_at is not None else time.time()
        for item, _ in [(i, w) for i, w in self._received if w <= t]:       # what it knew when it decided
            self.s.link(e.id, item, "INFORMED_BY", self.agent)
        self._received = [(i, w) for i, w in self._received if w > t]
        linked = set()
        for oid in dict.fromkeys(self._ran):
            if self.s.exists(oid):
                self.s.link(e.id, oid, "RAN", self.agent)
                linked.add(oid)
        reused = list(self._reused)
        ran_keys = {o.key for o in self.s.get_many(linked | set(reused))}
        for k in self._proposals:              # returned by the agent's own cache: its earlier observation
            if k not in ran_keys:
                reused += [o.id for o in self.s.by_key("S1", k)][:1]
        for oid in dict.fromkeys(reused):
            if oid not in linked and self.s.exists(oid):
                self.s.link(e.id, oid, "RAN", self.agent, reused=True)
        claims = [c for it in items if (c := self._claim(it, prov_refs, e.id)) is not None]
        self.s.announce(e, {"agent": self.agent, "iteration": self.iteration, "claims": [c.id for c in claims]})
        self.iteration += 1
        if not any(o.kind == "failed" for o in self.s.get_many(self._ran)):
            self._recent_failure_classes = set()           # failure classes met in the last iteration stay recent
        self._ran, self._reused, self._proposals = [], [], []
        return body

    def _claim(self, it: dict, prov_refs: list[dict], episode_id: str) -> Node | None:
        stmt = str(it.get("statement", "")).strip()
        if not stmt:
            return None
        status = it.get("epistemic_status") if it.get("epistemic_status") in EPISTEMIC_STATUS else "hypothesis"
        c = claim(stmt, status, self.agent, self.iteration, scope=str(it.get("scope", "")),
                  uncertainty=str(it.get("uncertainty", "")), prov=prov_refs, campaign_id=self.cfg.campaign_id)
        self.s.add(c, publish=False)
        self.s.link(c.id, episode_id, "STATED_IN", self.agent)
        about = set(DOMAIN.entities_in(stmt))
        cited = it.get("supporting")
        for x in cited if isinstance(cited, list) else []:
            key = DOMAIN.canonical(str(x))
            for o in [o for o in self.s.by_key("S1", key) if o.kind == "value"][:1]:
                self.s.link(c.id, o.id, "SUPPORTED_BY", self.agent, "llm")   # the agent's citation: not checked
                about.add(key)
        for key in about:
            if DOMAIN.valid(key):
                self.s.link(c.id, self.s.entity(key), "ABOUT", self.agent)
        for f in DOMAIN.features_named_in(stmt):
            self.s.link(c.id, self.s.feature(f), "ABOUT", self.agent)
        self.s.announce(c, {"agent": self.agent, "iteration": self.iteration})
        return c

    # ------------------------------------------------------------------ planning, critique, revision
    def task_query(self, text: str, entities: list[str] | None = None) -> retrieval.Query:
        """The current task: the text given, the entities it names, the agent's seed and recent proposals, and the
        failure classes it met recently."""
        xs = list(entities or []) + ([self.seed] if self.seed else []) + self._recent_proposals
        return retrieval.build_query(text, xs, self._recent_failure_classes)

    def _retrieve(self, space: str, q: retrieval.Query, gated: list | None = None, **kw) -> list:
        return retrieval.retrieve(self.s, space, q, self.cfg.retrieval_limit, retrieval.CHANNELS, self.emb,
                                  gated=gated, gate=self.cfg.gating, **kw)

    def _procedures(self, q: retrieval.Query) -> list[tuple[Node, str]]:
        return [(p, why) for p in self.s.all("S4", ("proc",)) if (why := retrieval.applicable(p, q, self.s))][
            :self.cfg.retrieval_limit]

    def _best(self, exclude: set) -> list[Node]:
        values = [o for o in self._observations("value") if not self.cfg.gating or retrieval.flag_of(self.s, o) is None]
        return [o for o in ranked(values) if o.id not in exclude][:BEST]

    def _sections(self, node: str, q: retrieval.Query) -> tuple[list, dict, list]:
        """(sections as (title, nodes, line function), retrieved nodes with their channel ranks, items to mark as
        delivered)."""
        d = lambda n: retrieval.describe(self.s, n, self.agent, self.cfg.gating)  # noqa: E731
        hits, out, deliver, self._gated = {}, [], [], []
        want = ROUTES.get(node, ())

        def take(name: str, found: list) -> list[Node]:
            for n, _, r in found:
                hits[n.id] = r
            return [n for n, _, _ in found]
        if "S5" in want:
            gs = self.s.pending_guidance(self.agent)
            deliver += gs
            out.append(("Guidance from the analysis agent (S5)", gs,
                        lambda g: _reminder(self.s.guidance_round(g.id)) + f"{g.text} [{g.data['epistemic_status']}]"))
        if "S4p" in want:
            procs = self._procedures(q)
            deliver += [p for p, _ in procs]
            out.append(("Procedures that apply now (S4)", [p for p, _ in procs],
                        lambda p, why=dict((p.id, w) for p, w in procs): f"{d(p)} Applies because {why[p.id]}."))
        if "S4k" in want:
            facts = take("S4k", self._retrieve("S4", q, self._gated, types=("fact",)))
            deliver += facts
            out.append(("Established team knowledge (S4), checked against the results", facts, d))
        shown: set = set()
        if "S1r" in want:
            rel = take("S1r", self._retrieve("S1", q, self._gated, keep=lambda n: n.kind == "value"))
            shown |= {n.id for n in rel}
            out.append((f"Results on {DOMAIN.entities} related to the current task (S1)", rel, d))
        if "S1b" in want:
            out.append(("Best results of the team so far, for reference (S1)", self._best(shown), d))
        if "S2own" in want:
            mine = sorted(self.s.by_key("S2", self.agent), key=lambda n: -n.created_at)[:3]
            out.append(("Your recent episodes and the lessons you drew, with the analysis agent's verdicts (S2, S3)",
                        mine, d))
        if "S2episodes" in want:
            out.append(("Related episodes of the team (S2)",
                        retrieval.related_episodes(self.s, q, self.agent, self.cfg.retrieval_limit), d))
        if "S2team" in want:
            team = take("S2team", self._retrieve("S2", q, self._gated, types=("clm",),
                                                 keep=lambda n: n.author != self.agent))
            out.append(("Related lessons of the team, with their verdicts (S2, S3)", team, d))
        if "S1f" in want:
            fails = take("S1f", self._retrieve("S1", q, self._gated, keep=lambda n: n.kind == "failed"))
            out.append(("Failed computations related to the task (S1)", fails, d))
        return out, hits, deliver

    def context(self, node: str, query: str) -> str:
        """The memory section added to a node's prompt; guidance and procedures shown here are marked delivered."""
        if not self.cfg.full:
            return ""
        q = self.task_query(query)
        sections, hits, deliver = self._sections(node, q)
        parts = [f"{title}:\n" + "\n".join(f"- {fn(n)}" for n in nodes) for title, nodes, fn in sections if nodes]
        if deliver:
            self.s.mark_delivered(deliver, self.agent, node)
            now_t = time.time()
            known = {i for i, _ in self._received}
            self._received += [(n.id, now_t) for n in deliver if n.id not in known]
        self.s.emit("context", {"agent": self.agent, "iteration": self.iteration, "node": node,
                                "entities": q.entities, "query": query[:200],
                                "sections": {t: [n.id for n in ns] for t, ns, _ in sections if ns},
                                "ranks": hits, "gated": self._gated,
                                "chars": sum(len(p) for p in parts)})
        return ("\n\nSHARED MEMORY\n" + "\n\n".join(parts)) if parts else ""

    # ------------------------------------------------------------------ on demand
    def answer(self, question: str, entity: str | None = None) -> str:
        """The query_memory tool: what the memory holds about the question and the entity asked about (observations,
        episodes and lessons, established knowledge; reliability-gated), each node labelled with its space and
        completed, with its Flowcept task."""
        t0 = time.time()
        q = self.task_query(question, [entity] if entity else None)
        if entity and DOMAIN.valid(entity):     # the entity asked about, not the agent's other ones
            q = retrieval.build_query(question, [entity], self._recent_failure_classes)
        lines, hits, gated = [], {}, []
        for sp in ("S1", "S2", "S4"):
            for n, _, r in self._retrieve(sp, q, gated):
                hits[n.id] = r
                task = retrieval.task_of(n)
                lines.append(f"[{sp} {n.type} {n.id}] {retrieval.describe(self.s, n, self.agent, self.cfg.gating)}"
                             + (f" (Flowcept task {task})" if task else ""))
        self.s.emit("memory_query", {"agent": self.agent, "iteration": self.iteration, "entities": q.entities,
                                     "question": question[:300], "entity": entity, "ranks": hits,
                                     "sections": {"answer": list(hits)}, "gated": gated,
                                     "seconds": round(time.time() - t0, 3)})
        return "\n".join(lines) if lines else "The shared memory has nothing related to this question yet."

    def tool(self):
        """The query_memory tool offered to the agent at experiment selection (LangChain StructuredTool)."""
        from langchain_core.tools import StructuredTool

        def query_memory(question: str, entity: str = "") -> str:
            return self.answer(question, entity or None)
        return StructuredTool.from_function(
            query_memory, name="query_memory",
            description=f"Ask the team's shared memory before deciding: results on a {DOMAIN.entity} and related "
                        f"ones, failures, statements with their verdicts, established knowledge, procedures. Args: "
                        f"question (text), entity (optional, the {DOMAIN.entity} you are considering, in "
                        f"{DOMAIN.notation}).")


def split_knowledge(text: str) -> tuple[str, list[dict]]:
    """Split a conclusion into its prose and the items of its KNOWLEDGE block (empty when absent or unreadable)."""
    m = list(_BLOCK.finditer(text or ""))
    if not m:
        return text, []
    body, block = text[:m[-1].start()].rstrip(), text[m[-1].end():]
    i, j = block.find("["), block.rfind("]")
    if i < 0 or j <= i:
        return body, []
    try:
        items = json.loads(block[i:j + 1], strict=False)   # line breaks inside strings are common
    except ValueError:
        log.warning("KNOWLEDGE block not readable as JSON; no knowledge stored for this conclusion")
        return body, []
    return body, [x for x in items if isinstance(x, dict)]

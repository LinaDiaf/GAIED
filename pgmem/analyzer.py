"""
Independent analysis agent: an online consumer of two sources, the memory (the topics of S1 observations and S2
episodes) and Flowcept's provenance stream (the records of the agents' LLM calls). It writes the three spaces it
owns and only those: judgments (S3), consolidated knowledge (S4) and guidance (S5); it never reads what it writes.

    python -m pgmem.analyzer        online, until stopped

Memory and provenance answer different questions: the memory says what was computed and what the agents stated;
the provenance says what the agents read and wrote in each LLM call, which the memory does not copy. The agent uses
the provenance for two things the memory cannot see:
  intent        the plan (plan, update nodes) and conclusions (conclude node) of each agent, read from its LLM calls,
                are checked against the campaign goal (goal drift)
  consumption   an agent whose LLM answer uses a result the memory holds as unreliable (often its own result, shown
                in its prompt by GAIED without any warning) is asked to reassess what it concluded from it

Four functions, in this order of priority:
  monitor       deterministic rules with O(1) state per event (indexes and counters in Redis, a bounded window of
                recent values): data quality and anomalous values (S1); confirmed causes and recurring failures of a
                class on entities that share a feature (S1); results moving away from the goal (S2); a statement
                citing an unreliable result (S2); an unreliable result used in an agent's LLM answer (provenance)
  judge         verdicts on statements (the LLM gives the form, code decides: pgmem/verification.py), re-checked
                only for the statements a new result can change; assessments of the guidance and procedures an agent
                received, on its next episode; goal drift (the LLM reads the agent's plan and conclusions from the
                provenance against the goal; kept only with a verbatim quote)
  consolidate   promotion to S4 of the generalizations that passed a code-verified rule with k = PGMEM_PROMOTION_K
                independent results: a failure boundary (k entities with the feature failed with the class, more
                failures than successes) and a statement about a group of entities supported with k results per
                group; retraction when later results stop supporting them; a procedure drafted (LLM) per boundary
  prescribe     guidance (S5) only where an agent can act on it, each with a machine-checkable expectation
  advise        strategy advice to improve the results, not on every event: when an agent has not improved its best
                result for PGMEM_ADVICE_STAGNATION iterations (to that agent), and for the team every
                PGMEM_ADVICE_EVERY new reliable results. The LLM reads the evidence the code assembles (values by
                feature, best entities, recent iterations, established knowledge, failures) and recommends to explore,
                abandon or refine a direction; code keeps only the recommendations the numbers allow (known features,
                candidate entities not computed yet, an abandoned direction poorer than the team's mean, no direction
                the failures or the results already rule out), and each is assessed on the next iteration it informs
                (applied: the agent followed it; effective: it broke the stagnation, or brought results above the
                team's mean)

The LLM is used to interpret (claim forms, explanations of failures, procedure drafts, the goal check) and to
propose strategy advice, which code checks against the results before any agent sees it. Its
work goes to a queue of its own, deduplicated by key and served only when no event waits, so that the deterministic
findings are never delayed and its cost grows with the number of distinct patterns, statements and episodes, not
with the number of events. Events are acknowledged once processed (Redis consumer groups, idempotent handlers); a
failed one stays pending and is retried.
"""
from __future__ import annotations

import json
import logging
import os
import socket
import re
import statistics
import time

import redis

from . import verification
from .config import Config
from .domain import DOMAIN
from .goal import quoted_in, score
from .llm import ADVISE_STRATEGY, DRAFT_PROCEDURE, EXPLAIN_FAILURES, GOAL_CHECK, AnalysisLLM
from .provenance import as_dict, as_float, make_source
from .retrieval import active, episode_outcome, flag_of, record as track_record, retracted
from .schema import ANALYST, Node, entity_node, fact, guidance, judgment, procedure
from .store import MemoryStore, normalize

log = logging.getLogger("pgmem.analyzer")
ME = ANALYST
TREND_ITERATIONS = 3      # results moving away from the goal: each of the last 3 iterations worse than the one before
EARLY_WARNING = 2         # distinct failures of a class on a feature before the agents are warned (S3, S5)
ANALYSIS_DEPTH = 3        # how far the impact analysis follows what rests on a node
MAD_SCALE = 0.6745        # modified z-score: 0.6745 (x - median) / MAD (Iglewicz and Hoaglin, 1993)
ANOMALY_Z = 3.5           # the usual threshold of the modified z-score
ANOMALY_WINDOW = 200      # recent reliable values an anomaly is judged against
ANOMALY_MIN = 8           # values needed before any value is called anomalous
EXCERPT = 1500            # characters of a plan or of conclusions read against the goal
INTENT_KEPT = 20          # last plans and conclusions of each agent kept for the goal checks
INTENT_WAIT_S = 120       # how long a goal check waits for the provenance of the agent's LLM calls
PLAN_NODES = ("plan", "update")           # GAIED's nodes whose answer is the agent's plan
_SMILES_CHAR = r"A-Za-z0-9@+\-\[\]()=#$/\\%."
ADVICE_ACTIONS = ("explore", "abandon", "refine")
ADVICE_MAX = 3            # recommendations kept per advice
ADVICE_TOP = 8            # best entities shown to the LLM
ADVICE_RECENT = 4         # recent iterations of the agent shown to the LLM


def _as_text(v) -> str:
    """LLM answers sometimes give a list or an object where the schema expects text."""
    if isinstance(v, (list, tuple)):
        return "; ".join(_as_text(x).strip().rstrip(".") for x in v if x not in (None, ""))
    if isinstance(v, dict):
        return "; ".join(f"{k}: {_as_text(x)}" for k, x in v.items())
    return "" if v is None else str(v)


class Analyzer:
    def __init__(self, store: MemoryStore, cfg: Config, llm: AnalysisLLM | None = None, source=None,
                 consumer: str | None = None) -> None:
        self.s, self.g, self.cfg = store, store.graph, cfg
        self.llm = llm if llm is not None else AnalysisLLM()
        self.source = source
        self.view = verification.StoreView(store)
        self.inputs = {store.topic("S1"): self._on_s1, store.topic("S2"): self._on_s2}
        self.tasks = store._k("analyzer", "tasks")
        self.group = cfg.analyzer_group
        self.consumer = consumer or f"{socket.gethostname()}-{os.getpid()}"
        self.stats_key = store._k("analyzer", "stats")
        if source is not None:
            store.r.hsetnx(self.stats_key, "provenance_records", 0)
        for stream in list(self.inputs) + [self.tasks]:
            try:
                store.r.xgroup_create(stream, self.group, id="0", mkstream=True)
            except redis.exceptions.ResponseError as exc:
                if "BUSYGROUP" not in str(exc):
                    raise

    def _k(self, *parts: str) -> str:
        return self.s._k("analyzer", *parts)

    def _stat(self, name: str, inc: float = 1) -> None:
        self.s.r.hincrbyfloat(self.stats_key, name, inc)

    # ================================================================== main loop
    def _read(self, stream: str, count: int, block_ms: int | None, retry_idle_ms: int) -> list:
        claimed = self.s.r.xautoclaim(stream, self.group, self.consumer, min_idle_time=retry_idle_ms,
                                      start_id="0-0", count=count)
        msgs = list(claimed[1]) if claimed else []
        for _, batch in self.s.r.xreadgroup(self.group, self.consumer, {stream: ">"}, count=count,
                                            block=block_ms) or []:
            msgs.extend(batch)
        return msgs

    def step(self, block_ms: int = 1000, retry_idle_ms: int = 30000) -> int:
        """Process what is available, deterministic work first: S1 events (observations change what the other
        rules see), then S2 events, then new provenance records; one task of the LLM queue only when none came."""
        n = 0
        for stream, handler in self.inputs.items():
            n += sum(self._handle(stream, i, f, handler) for i, f in self._read(stream, 50, None, retry_idle_ms))
        if self.source is not None:
            for rec in self.source.poll():
                self._on_provenance(rec)
                self._stat("provenance_records")
                n += 1
        if n == 0:
            n += sum(self._handle(self.tasks, i, f, self._on_task)
                     for i, f in self._read(self.tasks, 1, None, retry_idle_ms))
        if n == 0 and block_ms:
            time.sleep(block_ms / 1000)
        return n

    def _handle(self, stream: str, msg_id: str, fields: dict, handler) -> bool:
        done = self._k("done", stream.rsplit(":", 2)[-2])
        if self.s.r.sismember(done, msg_id):
            self.s.r.xack(stream, self.group, msg_id)
            return False
        t0 = time.time()
        try:
            handler(fields.get("event", ""), json.loads(fields.get("payload") or "{}"))
        except LookupError as exc:                # waiting for a provenance record: retried later
            log.debug("%s %s waits (%s)", stream.rsplit(":", 2)[-2], msg_id, exc)
            return False
        except Exception as exc:  # noqa: BLE001 - kept pending, retried later: no analysis work is lost
            log.warning("%s %s left pending (%s: %s)", stream.rsplit(":", 2)[-2], msg_id, type(exc).__name__, exc)
            return False
        finally:   # overhead of the analysis agent, kept for the evaluation
            self._stat("event_seconds", time.time() - t0)
        self.s.r.sadd(done, msg_id)
        self.s.r.xack(stream, self.group, msg_id)
        return True

    def run_forever(self) -> None:
        log.info("analysis agent started (namespace %s, consumer %s)", self.s.ns, self.consumer)
        while True:
            self.step()

    def _on_s1(self, event: str, p: dict) -> None:
        o = self.s.get(p.get("node", ""))
        if o is None or event == "obs:merged":
            return
        if o.kind == "value":
            self._on_value(o)
        else:
            self._on_failure(o)

    def _on_s2(self, event: str, p: dict) -> None:
        n = self.s.get(p.get("node", ""))
        if n is None:
            return
        if n.type == "att":
            self._assess(n)
            self._on_episode(n)
        elif n.type == "clm":
            self._on_claim(n)

    # ================================================================== writing S3, S4, S5
    def _fired(self, rule: str, key: str) -> str | None:
        return self.s.r.hget(self._k("fired"), f"{rule}|{key}")

    def _judge(self, kind: str, rule: str, key: str, text: str, status: str, problem_type: str | None = None,
               judges: list[str] = (), based_on: list[str] = (), about: str | None = None,
               data: dict | None = None, prov: list[dict] | None = None, once: bool = True) -> tuple[str, bool]:
        """A judgment (S3), written once per rule and key: it JUDGES what it is about and is BASED_ON its
        evidence, all of which existed before it. Returns (id, new)."""
        if once and (jid := self._fired(rule, key)):
            return jid, False
        j = judgment(kind, rule, key, text, status, problem_type, data, prov, self.cfg.campaign_id)
        self.s.add(j, {"rule": rule})
        if once:
            self.s.r.hset(self._k("fired"), f"{rule}|{key}", j.id)
        for t in dict.fromkeys(judges):
            if self.s.exists(t):
                self.s.link(j.id, t, "JUDGES", ME)
        for t in dict.fromkeys(based_on):
            if self.s.exists(t) and t not in judges:
                self.s.link(j.id, t, "BASED_ON", ME)
        if about and self.s.exists(about):
            self.s.link(j.id, about, "ABOUT", ME)
        return j.id, True

    def _guide(self, message: str, problem_type: str, status: str, applies: list[str], target: str = "*",
               check: dict | None = None) -> str | None:
        """Guidance (S5) to an agent (or "*"), linked to what it applies."""
        if not self.cfg.guidance:                # ablation: the agents only read the memory
            return None
        g = guidance(message, problem_type, status, target, check or {}, self.cfg.campaign_id)
        gid = self.s.add_guidance(g)
        for t in dict.fromkeys(applies):
            if self.s.exists(t):
                self.s.link(gid, t, "APPLIES", ME)
        return gid

    def _retract(self, node: Node, rule: str, text: str, based_on: list[str]) -> str | None:
        """Withdraw a fact or a procedure (S4): a retraction judgment JUDGES it; the node itself is not changed."""
        if retracted(self.s, node.id) is not None:
            return None
        jid, _ = self._judge("retraction", rule, node.id, text, "observation", "scientific_contradiction"
                             if node.type == "fact" else "workflow", judges=[node.id], based_on=based_on)
        for e in self.g.incoming(node.id, ["DERIVED_FROM"]):           # procedures resting on a withdrawn fact
            p = self.s.get(e["source"])
            if p is not None:
                self._retract(p, rule, f"The procedure \"{p.text}\" rests on a withdrawn fact: {node.text}", [jid])
        return jid

    def _defer(self, task: str, key: str, **payload) -> None:
        """Interpretation by the LLM, done when no event is waiting; one task per key."""
        if not self.s.r.sadd(self._k("queued"), f"{task}|{key}"):
            return
        self.s.r.xadd(self.tasks, {"event": task, "payload": json.dumps({**payload, "key": key,
                                                                          "queued_at": time.time()})})

    def _on_task(self, task: str, p: dict) -> None:
        {"explain": self._task_explain, "draft": self._task_draft, "extract": self._task_extract,
         "goal_check": self._task_goal_check, "advise": self._task_advise}[task](p)
        self._stat("task_wait_seconds", time.time() - p["queued_at"])
        self._stat("tasks")

    def _llm_json(self, system: str, user: str, with_goal: bool = True) -> dict:
        self._stat("llm_calls")
        goal = self.s.goal_text() if with_goal else ""
        return self.llm.ask_json(system, f"{goal}\n\n{user}" if goal else user)

    def _impact(self, node: str) -> list[dict]:
        """What rests on a node (impact analysis), through IMPACT edges, up to ANALYSIS_DEPTH."""
        return [{"node": r.node, "depth": r.depth, "via": [e["type"] for e in r.path]}
                for r in self.g.dependents(node, ANALYSIS_DEPTH)]

    # ================================================================== monitor: S1 values
    def _window(self) -> list[float]:
        return [float(x) for x in self.s.r.lrange(self._k("window"), 0, -1)]

    def _anomaly(self, v: float) -> str | None:
        """A value far from the recent reliable values (modified z-score on the median and the MAD)."""
        w = self._window()
        if len(w) < ANOMALY_MIN:
            return None
        med = statistics.median(w)
        mad = statistics.median(abs(x - med) for x in w)
        if mad == 0:
            return None
        z = MAD_SCALE * (v - med) / mad
        if abs(z) < ANOMALY_Z:
            return None
        return (f"value {v:.4g} {DOMAIN.unit} is far from the {len(w)} recent reliable values (median {med:.4g}, "
                f"modified z-score {z:.1f}); it needs confirmation").replace("  ", " ")

    def _on_value(self, o: Node) -> None:
        issues = DOMAIN.data_quality_issues(o.data.get("value"), o.data.get("conditions", {}))
        if issues:
            self._flag(o, "; ".join(issues), "unreliable_result", "observation")
            return
        why = self._anomaly(float(o.data["value"]))
        if why:
            self._flag(o, why, "anomalous_value", "hypothesis")
            return
        if not self.view.admit(o.key, float(o.data["value"]), o.id):
            return                                # not the first reliable value of this entity
        self.s.r.lpush(self._k("window"), o.data["value"])
        self.s.r.ltrim(self._k("window"), 0, ANOMALY_WINDOW - 1)
        for f in DOMAIN.features(o.key):
            self.s.r.sadd(self._k("ok", f), o.key)
        self._recheck(o.key, o.id)
        self._boundaries_after_success(o)
        self._review_due()

    def _flag(self, o: Node, reason: str, rule: str, status: str) -> None:
        """An observation that should not be built on: judged (S3) and left out of verdicts and consolidation; the
        authors of what rests on it in the memory are asked to reassess it, and so is any agent whose LLM answers
        use it later (provenance, _consumed)."""
        impact = self._impact(o.id)
        jid, new = self._judge("diagnosis", rule, o.id, f"Result {o.text} is not reliable: {reason}", status,
                               "data_quality", judges=[o.id], based_on=[o.id], about=entity_node(o.key),
                               data={"reason": reason, "affected": impact}, prov=o.prov)
        if not new:
            return
        self.s.r.hset(self._k("flagged"), o.id, jid)
        for spelling in {o.key, o.data.get("spelling") or o.key}:
            self.s.r.hset(self._k("flagged_spelling"), spelling, o.id)
        if self.view.withdraw(o.key, o.id):      # it had been counted: verdicts that used it may change
            for f in DOMAIN.features(o.key):
                self.s.r.srem(self._k("ok", f), o.key)
            self._recheck(o.key, jid)
        claims = [self.s.get(d["node"]) for d in impact if d["node"].startswith("clm:")]
        for author in sorted({c.author for c in claims if c is not None}):
            if not self.s.r.sadd(self._k("reassess"), f"{author}|{o.id}"):
                continue                         # this author was already asked about this result
            mine = [c for c in claims if c is not None and c.author == author]
            self._guide(f"The result {o.text} is not reliable ({reason}). Reassess your statement(s) resting on it: "
                        + "; ".join(f"\"{c.text[:120]}\"" for c in mine[:3]) + ".", "data_quality", status, [jid],
                        author, {"reassess_obs": [o.id]})

    # ================================================================== monitor: S1 failures
    def _on_failure(self, o: Node) -> None:
        fclass, key = o.data["failure_class"], o.key
        cause = DOMAIN.confirm_cause(fclass, o.data.get("spelling") or key)
        if cause:                                 # a deterministic check confirms the cause
            self._judge("explanation", "confirmed_cause", key, f"{key} fails with {fclass}: {cause} (confirmed)",
                        "explanation", "technical_failure", judges=[o.id], based_on=[o.id],
                        data={"explanation": cause, "deterministic": True})
        feats = sorted(DOMAIN.features(key)) if DOMAIN.valid(key) else []
        for f in feats or ["*"]:                  # "*": entities without any feature (e.g. not well-formed)
            self.s.r.sadd(self._k("fail", f, fclass), key)
        self.s.r.sadd(self._k("failed_entities"), key)
        best = None
        for f in feats:
            n_fail, n_ok = self.s.r.scard(self._k("fail", f, fclass)), self.s.r.scard(self._k("ok", f))
            rank = (n_fail / (n_fail + n_ok), n_fail)
            if n_fail >= EARLY_WARNING and n_fail > n_ok and (best is None or rank > best[0]):
                best = (rank, f)
        feat = best[1] if best else None
        if feat is None and self.s.r.scard(self._k("fail", "*", fclass)) < EARLY_WARNING:
            return
        self._pattern(fclass, feat)

    def _failures(self, fclass: str, feat: str | None) -> list[Node]:
        keys = self.s.r.smembers(self._k("fail", feat or "*", fclass))
        return [o for k in sorted(keys) for o in self.s.by_key("S1", k) if o.kind == "failed"
                and o.data["failure_class"] == fclass]

    def _pattern(self, fclass: str, feat: str | None) -> None:
        """Recurring failures of a class on entities with a feature (or on any entities): warned at once, explained
        by the LLM later, consolidated into a failure boundary when they reach k entities."""
        key = f"{fclass}|{feat or '*'}"
        fails = self._failures(fclass, feat)
        keys = sorted({o.key for o in fails})
        what = DOMAIN.with_feature(feat) if feat else f"different {DOMAIN.entities}"
        about = self.s.feature(feat) if feat else None
        did, new = self._judge("diagnosis", "recurring_failure", key, f"{len(keys)} {what} failed with {fclass}: "
                               + ", ".join(keys[:8]), "observation", "technical_failure", judges=[o.id for o in fails],
                               about=about, data={"failure_class": fclass, "feature": feat},
                               prov=[r for o in fails for r in o.prov][:20])
        if new:
            if fclass == DOMAIN.invalid_class:
                msg, check = (f"Several proposed {DOMAIN.entities} are not well-formed ({fclass}: "
                              f"{', '.join(keys[:5])}). Check the {DOMAIN.notation} of every proposal."),\
                    {"failure_class": fclass, "valid_entities": True}
            else:
                msg = (f"Computations of {what} fail repeatedly with {fclass} ({', '.join(keys[:5])}). Avoid proposing "
                       + (f"{DOMAIN.with_feature(feat)}." if feat else f"{DOMAIN.entities} like these."))
                check = {"failure_class": fclass, "feature": feat, "avoid_keys": keys}
            self._guide(msg, "technical_failure", "observation", [did], check=check)
            self._defer("explain", key, diagnosis=did, failure_class=fclass, feature=feat)
        if len(keys) >= self.cfg.promotion_k:
            self._promote_boundary(key, fclass, feat, fails, did)

    # ================================================================== consolidate: failure boundaries
    def _promote_boundary(self, key: str, fclass: str, feat: str | None, fails: list[Node], did: str) -> None:
        if self.s.r.hget(self._k("boundary"), key):
            return
        keys = sorted({o.key for o in fails})
        n_ok = self.s.r.scard(self._k("ok", feat)) if feat else 0
        what = DOMAIN.with_feature(feat) if feat else f"{DOMAIN.entities} of several kinds"
        f = fact("failure_boundary", key, f"Computations of {what} fail with {fclass}",
                 {"failure_class": fclass, "feature": feat, "entities": keys, "failed": len(keys), "succeeded": n_ok,
                  "support": f"{len(keys)} {DOMAIN.entities} failed, {n_ok} succeeded"}, self.cfg.campaign_id)
        self.s.add(f, {"rule": "failure_boundary"})
        self.s.r.hset(self._k("boundary"), key, f.id)
        for t in [did] + [o.id for o in fails][:20]:
            self.s.link(f.id, t, "PROMOTED_FROM", ME)
        if feat:
            self.s.link(f.id, self.s.feature(feat), "ABOUT", ME)
        self._defer("draft", key, fact=f.id, failure_class=fclass, feature=feat)

    def _boundaries_after_success(self, o: Node) -> None:
        """A boundary no longer holds when the entities with its feature succeed at least as often as they fail."""
        for feat in DOMAIN.features(o.key):
            for key, fid in self.s.r.hgetall(self._k("boundary")).items():
                fclass, f = key.split("|", 1)
                if f != feat:
                    continue
                b = self.s.get(fid)
                n_fail, n_ok = self.s.r.scard(self._k("fail", feat, fclass)), self.s.r.scard(self._k("ok", feat))
                if b is None or not active(self.s, b) or n_ok < n_fail:
                    continue
                jid = self._retract(b, "boundary_withdrawn", f"{b.text}: no longer supported ({n_fail} failed, "
                                    f"{n_ok} succeeded since)", [o.id])
                if jid:
                    self._guide(f"Established knowledge withdrawn: \"{b.text}\" no longer holds ({n_ok} "
                                f"{DOMAIN.with_feature(feat)} succeeded). Do not avoid them for this reason.",
                                "technical_failure", "observation", [jid])

    # ================================================================== judge: statements
    def _on_claim(self, c: Node) -> None:
        cited = [self.s.get(e["target"]) for e in self.g.outgoing(c.id, ["SUPPORTED_BY"])]
        for o in cited:
            why = flag_of(self.s, o) if o is not None else None
            if why:
                jid, new = self._judge("diagnosis", "claim_on_unreliable_result", f"{c.id}|{o.id}",
                                       f"The statement \"{c.text[:160]}\" rests on an unreliable result ({o.text}: "
                                       f"{why})", "observation", "data_quality", judges=[c.id], based_on=[o.id])
                if new and self.s.r.sadd(self._k("reassess"), f"{c.author}|{o.id}"):
                    self._guide(f"Your statement \"{c.text[:160]}\" rests on an unreliable result ({o.text}: {why}); "
                                "reassess it.", "data_quality", "observation", [jid], c.author,
                                {"reassess_obs": [o.id]})
        if verification.could_be_checked(c.text):
            self._defer("extract", c.id, claim=c.id)    # the LLM puts it in a checkable form, later
        else:                                           # names no entity, number or feature: fits no form
            res = verification.check({"form": "none"}, self.view)
            verification.record(self.s, c, {"form": "none"}, res, "new statement", self.cfg.campaign_id)

    def _task_extract(self, p: dict) -> None:
        c = self.s.get(p["claim"])
        if c is None or verification.latest_verdict(self.s, c.id) is not None:
            return
        measured = ", ".join(sorted(self.s.r.hkeys(self._k("value"))))[:3000]
        form = verification.normalize(self._llm_json(verification.extraction_prompt(),
                                                     f"Statement: {c.text}\nMeasured {DOMAIN.entities}: {measured}",
                                                     with_goal=False))
        for e in verification.entities_in_scope(form):
            self.s.r.sadd(self._k("scope", e), c.id)
        self._verdict(c, form, "new statement")

    def _recheck(self, entity: str, trigger: str) -> None:
        """A value admitted or withdrawn: re-check only the statements whose verdict it can change."""
        for cid in self.s.r.sunion(self._k("scope", entity), self._k("scope", "*")):
            c, v = self.s.get(cid), verification.latest_verdict(self.s, cid)
            if c is not None and v is not None:
                self._verdict(c, v.data["form"], f"result {trigger}")

    def _verdict(self, c: Node, form: dict, trigger: str) -> None:
        res = verification.check(form, self.view)
        j, prev = verification.record(self.s, c, form, res, trigger, self.cfg.campaign_id)
        if j is None:
            return
        self._stat("verdicts")
        if res["verdict"] == "contradicted" and prev != "contradicted":
            self._guide(f"Your statement \"{c.text[:160]}\" is contradicted by the team's results ({res['reason']}). "
                        "Treat it as not established; revise or test it.", "scientific_contradiction",
                        "observation", [j.id], c.author, {"revise_claim": c.id})
        fid = self.s.r.hget(self._k("promoted"), c.id)
        if fid and res["verdict"] != "supported":
            f = self.s.get(fid)
            if f is not None and self._retract(f, "fact_withdrawn", f"{f.text}: the results no longer support it "
                                               f"({res['reason']})", [j.id]):
                self._guide(f"Established knowledge withdrawn: \"{f.text}\" is no longer supported by the results "
                            f"({res['reason']}).", "scientific_contradiction", "observation", [fid])
        elif res["verdict"] == "supported" and verification.involves_group(form) and res["n"] >= self.cfg.promotion_k:
            self._promote(c, form, res, j)

    # ================================================================== consolidate: verified generalizations
    def _promote(self, c: Node, form: dict, res: dict, j: Node) -> None:
        """A statement about a group of entities (a feature effect, a bound on a group's mean, a comparison with a
        group), supported with k entities per group, becomes established knowledge. One fact per form."""
        if form["form"] == "feature_effect":
            kind, key = "feature_effect", f"{form['feature']}|{form['direction']}"
            name = form["feature"].replace("_", " ")
            text = (f"{DOMAIN.entities.capitalize()} with {name} have a "
                    f"{'higher' if form['direction'] == 'increases' else 'lower'} {DOMAIN.quantity.replace('_', ' ')}")
            feats = [form["feature"]]
        else:
            kind, key = "group_statement", json.dumps(form, sort_keys=True)
            text = c.text
            feats = [str(form.get(k))[len(verification.GROUP):] for k in ("entity", "a", "b")
                     if verification.is_group(str(form.get(k, "")))]
        if self.s.r.hget(self._k("effect"), key):
            return
        f = fact(kind, key, text, {"form": form, "test": res["reason"], "n": res["n"],
                                   "support": f"verified on the results: {res['reason']}; stated by {c.author}"},
                 self.cfg.campaign_id)
        self.s.add(f, {"rule": kind})
        self.s.r.hset(self._k("effect"), key, f.id)
        self.s.r.hset(self._k("promoted"), c.id, f.id)
        self.s.link(f.id, c.id, "PROMOTED_FROM", ME)
        self.s.link(f.id, j.id, "PROMOTED_FROM", ME)
        for oid in res["evidence"]:
            if self.s.exists(oid):
                self.s.link(f.id, oid, "SUPPORTED_BY", ME)
        for name in feats:
            self.s.link(f.id, self.s.feature(name), "ABOUT", ME)

    # ================================================================== monitor and judge: episodes
    def _on_episode(self, a: Node) -> None:
        away = self._moving_away(a)
        if self.cfg.goal_check:
            self._defer("goal_check", a.id, episode=a.id, moving_away=away)
        self._stagnation(a)

    def _score(self, a: Node) -> float | None:
        """How close an iteration's own reliable results are to the goal: the mean of their scores."""
        vals = episode_outcome(self.s, a)["values"]
        return sum(score(v) for v in vals) / len(vals) if vals else None

    def _moving_away(self, a: Node) -> str | None:
        """Results moving away from the goal: each of the agent's last TREND_ITERATIONS scored iterations worse than
        the one before. An observation on the numbers alone."""
        mine = sorted((n for n in self.s.by_key("S2", a.author) if n.type == "att" and n.created_at <= a.created_at),
                      key=lambda n: n.created_at)[-2 * TREND_ITERATIONS:]
        scored = [(n, s) for n in mine if (s := self._score(n)) is not None][-TREND_ITERATIONS:]
        if len(scored) < TREND_ITERATIONS or scored[-1][0].id != a.id or any(
                later >= earlier for (_, earlier), (_, later) in zip(scored, scored[1:])):
            return None
        jid, _ = self._judge("diagnosis", "moving_away_from_goal", a.id,
                             f"{a.author}: the results of its last {TREND_ITERATIONS} iterations moved away from the "
                             "campaign goal (scores " + ", ".join(f"{s:.4g}" for _, s in scored) + ")",
                             "observation", "workflow", judges=[a.id], based_on=[n.id for n, _ in scored])
        return jid

    def _assess(self, a: Node) -> None:
        """Was what informed this episode (the guidance, facts and procedures the agent had received) applied in its
        decision, and effective in its outcome? Judged once per item and agent, on the first episode it informed."""
        out = episode_outcome(self.s, a)
        keys = set(out["keys"])
        outcome = [o for o in out["observations"] if o.id not in out["reused_ids"]]     # its own computations
        for item_id in [e["target"] for e in self.g.outgoing(a.id, ["INFORMED_BY"])]:
            key = self._assessment_key(item_id, a.author)
            if not self.s.r.sadd(self._k("assessed"), key):
                continue
            item = self.s.get(item_id)
            if item is None:
                continue
            check = item.data.get("check", {}) if item.type == "gd" else {
                "failure_class": item.data.get("failure_class"), "feature": item.data.get("feature")}
            if not check:
                continue                         # informational: nothing to judge
            if check.get("goal_drift"):
                self.s.r.srem(self._k("assessed"), key)    # judged by the goal check
                continue
            applied, effective = self._outcome(check, a, keys, outcome)
            if applied is None and effective is None:
                continue
            jid, _ = self._judge("assessment", "assessment", key,
                                 f"{item.type} {item_id} for {a.author}: applied {applied}, effective {effective}",
                                 "observation", None, judges=[item_id], based_on=[a.id],
                                 data={"agent": a.author, "applied": applied, "effective": effective})
            self._stat("assessments")
            if effective is False:
                self._no_longer_effective(item, a, jid)

    def _assessment_key(self, item_id: str, agent: str) -> str:
        """Guidance is assessed once per agent and delivery round (a reminder opens a new round)."""
        rnd = self.s.guidance_round(item_id) if item_id.startswith("gd:") else 1
        return f"{item_id}|{agent}" + (f"|r{rnd}" if rnd > 1 else "")

    def _outcome(self, check: dict, a: Node, keys: set, outcome: list[Node]) -> tuple:
        if check.get("advice"):
            return self._advice_outcome(check, keys, outcome)
        if check.get("valid_entities"):
            return (all(DOMAIN.valid(k) for k in keys), None) if keys else (None, None)
        if check.get("reassess_obs") or check.get("revise_claim"):
            mine = self.s.get_many(e["source"] for e in self.g.incoming(a.id, ["STATED_IN"]))
            bad = set(check.get("reassess_obs") or [])
            old = self.s.get(check["revise_claim"]) if check.get("revise_claim") else None
            repeats = any(normalize(c.text) == normalize(old.text) for c in mine) if old else False
            cites = any(e["target"] in bad for c in mine for e in self.g.outgoing(c.id, ["SUPPORTED_BY"]))
            return not (repeats or cites), None
        feat, fclass, avoid = check.get("feature"), check.get("failure_class"), set(check.get("avoid_keys") or [])
        if not (feat or avoid or fclass) or not keys:
            return None, None                    # nothing to avoid, or no decision to judge
        carries = feat is not None and any(feat in DOMAIN.features(k) for k in keys)
        applied = not (avoid & keys) and not carries
        refailed = [o for o in outcome if o.kind == "failed" and o.data["failure_class"] == fclass]
        recomputed = [o for o in outcome if o.key in avoid]
        return applied, (not refailed and not recomputed) if applied else None

    def _no_longer_effective(self, item: Node, a: Node, jid: str) -> None:
        """A procedure (or the boundary guidance behind it) that worked before and did not this time is withdrawn:
        the failing feature may have changed."""
        procs = [item] if item.type == "proc" else [
            p for e in self.g.outgoing(item.id, ["APPLIES"]) if (p := self.s.get(e["target"])) and p.type == "proc"]
        for p in procs:
            if track_record(self.s, p.id).get("effective", 0) and self._retract(
                    p, "procedure_no_longer_effective", f"The procedure \"{p.text}\" worked before but not in the "
                    f"last iteration of {a.author}: it may be outdated", [jid]):
                self._guide(f"The procedure \"{p.text}\" no longer has its expected effect: it may be outdated. "
                            "Watch for failures on other features.", "workflow", "observation", [p.id])

    # ================================================================== LLM tasks
    def _task_explain(self, p: dict) -> None:
        """A candidate explanation of a failure pattern: a hypothesis that EXPLAINS the failures (origin llm)."""
        fails = self._failures(p["failure_class"], p["feature"])[:10]
        expl = self._llm_json(EXPLAIN_FAILURES, f"Error class: {p['failure_class']}\nShared {DOMAIN.feature}: "
                              f"{p['feature'] or 'none'}\n" + "\n".join(f"{o.key}: {o.data['error'][:200]}"
                                                                      for o in fails))
        if not expl.get("explanation"):
            return
        jid, new = self._judge("explanation", "failure_explanation", p["key"], f"Proposed explanation of the "
                               f"{p['failure_class']} failures: {_as_text(expl['explanation'])}", "hypothesis",
                               "technical_failure", based_on=[p["diagnosis"]],
                               data={"explanation": _as_text(expl["explanation"])})
        if new:
            for o in fails:
                self.s.link(jid, o.id, "EXPLAINS", ME, "llm")

    def _task_draft(self, p: dict) -> None:
        b = self.s.get(p["fact"])
        if b is None or self.s.by_key("S4", f"proc|{p['key']}") or not active(self.s, b):
            return
        fails = self._failures(p["failure_class"], p["feature"])[:10]
        d = self._llm_json(DRAFT_PROCEDURE, f"Failure boundary: {b.text}\nFailures:\n"
                           + "\n".join(f"- {o.text}: {o.data['error'][:200]}" for o in fails))
        if not d.get("actions"):
            self.s.r.srem(self._k("queued"), f"draft|{p['key']}")        # an unusable draft may be asked again
            return
        x = {k: _as_text(d.get(k, "")) for k in ("text", "trigger", "actions", "expected_outcome", "limitations")}
        proc = procedure(f"proc|{p['key']}", x["text"] or f"Procedure for {b.text}", x["trigger"], x["actions"],
                         x["expected_outcome"], x["limitations"], p["failure_class"], p["feature"],
                         self.cfg.campaign_id)
        self.s.add(proc, {"rule": "procedure"})
        self.s.link(proc.id, b.id, "DERIVED_FROM", ME)
        if p["feature"]:
            self.s.link(proc.id, self.s.feature(p["feature"]), "ABOUT", ME)

    def _intent(self, a: Node) -> tuple[str, list[dict]] | None:
        """The plan and conclusions of the agent's iteration, as its LLM calls recorded them in Flowcept: the last plan
        before the iteration's proposals and the conclusions written after them. None while not received."""
        t0, t1 = a.data.get("decided_at") or 0.0, a.created_at
        calls = [json.loads(c) for c in self.s.r.lrange(self._k("intent", a.author), 0, -1)]
        concl = [c for c in calls if c["part"] == "conclusion" and t0 <= c["t"] <= t1 + 5]   # precedes the episode
        if not concl:
            return None
        plan = [c for c in calls if c["part"] == "plan" and c["t"] <= t0][-1:]
        text = "\n".join(c["text"] for c in plan + concl[-1:])
        return text, [{"task_id": c["task"], "subtype": "llm_call"} for c in plan + concl[-1:] if c["task"]]

    def _task_goal_check(self, p: dict) -> None:
        """The LLM reads an iteration's plan and conclusions, taken from the provenance, against the goal. A drift it
        reports is kept only when the sentence it quotes is in the agent's own text: then a judgment (hypothesis),
        referring to the LLM calls it was read from, and the goal recalled to the agent. The same reading assesses
        the goal reminders the agent received before this iteration."""
        a = self.s.get(p["episode"])
        if a is None:
            return
        got = self._intent(a)
        if got is None:
            if time.time() - a.created_at < INTENT_WAIT_S:
                raise LookupError("the provenance of this iteration has not arrived yet")   # retried later
            self._stat("goal_checks_without_provenance")
            return
        text, prov = got
        goal = self.s.goal() or self.cfg.goal
        away = f"\nObservation: {self.s.get(p['moving_away']).text}" if p.get("moving_away") else ""
        ans = self._llm_json(GOAL_CHECK, f"Campaign goal: {goal}{away}\n\nAgent {a.author}, iteration "
                             f"{a.data.get('iteration')}:\n{text}", with_goal=False)
        if not isinstance(ans.get("aligned"), bool):
            return
        quote = str(ans.get("quote") or "")
        drift = ans["aligned"] is False and quoted_in(quote, text)
        self._stat("goal_checks")
        if ans["aligned"] is False and not drift:
            self._stat("goal_drift_unquoted")
        self._assess_goal_reminders(a, drift)
        if not drift:
            return
        jid, new = self._judge("diagnosis", "goal_drift", a.id, f"{a.author} may no longer pursue the campaign goal: "
                               f"\"{quote}\" ({_as_text(ans.get('reason'))})", "hypothesis", "workflow",
                               judges=[a.id], based_on=[p["moving_away"]] if p.get("moving_away") else [],
                               data={"quote": quote}, prov=prov)
        if new and not any(g.data["check"].get("goal_drift") for g in self.s.pending_guidance(a.author)):
            self._guide(f"Your plan or conclusions say: \"{quote}\". This may go against the campaign goal: {goal}. "
                        f"Choose your next {DOMAIN.entities} for that goal.", "workflow", "hypothesis", [jid],
                        a.author, {"goal_drift": a.id})

    def _assess_goal_reminders(self, a: Node, drift: bool) -> None:
        for gid in [e["target"] for e in self.g.outgoing(a.id, ["INFORMED_BY"])]:
            g = self.s.get(gid)
            if g is None or g.type != "gd" or not g.data["check"].get("goal_drift") or not self.s.r.sadd(
                    self._k("assessed"), f"{gid}|{a.author}"):
                continue
            before = self.s.get(g.data["check"]["goal_drift"])
            s0, s1 = (self._score(before) if before else None), self._score(a)
            effective = None if drift or s0 is None or s1 is None else s1 > s0
            self._judge("assessment", "assessment", f"{gid}|{a.author}", f"goal reminder {gid} for {a.author}: "
                        f"applied {not drift}, effective {effective}", "observation", None, judges=[gid],
                        based_on=[a.id], data={"agent": a.author, "applied": not drift, "effective": effective})

    # ================================================================== advise: strategy advice (LLM, checked by code)
    def _advising(self) -> bool:
        return self.cfg.advice and self.cfg.guidance

    def _reliable_count(self) -> int:
        return int(self.s.r.hlen(self.view.k_value))

    def _stagnation(self, a: Node) -> None:
        """Consecutive iterations of an agent that did not improve its best reliable result (an iteration without any
        new reliable result counts as one); at PGMEM_ADVICE_STAGNATION of them, advice to that agent is queued for
        the LLM and the count starts again."""
        if not self._advising() or self.cfg.advice_stagnation <= 0:
            return
        key = self._k("stagnation", a.author)
        if episode_outcome(self.s, a)["improved"]:
            self.s.r.delete(key)
            return
        if self.s.r.incr(key) < self.cfg.advice_stagnation:
            return
        self.s.r.delete(key)
        if self._reliable_count() >= self.cfg.advice_min_results:
            self._defer("advise", f"stagnation|{a.id}", scope=a.author, episode=a.id)

    def _review_due(self) -> None:
        """Every PGMEM_ADVICE_EVERY new reliable results (and once the team has PGMEM_ADVICE_MIN_RESULTS), a review of
        the team's strategy is queued for the LLM."""
        if not self._advising() or self.cfg.advice_every <= 0:
            return
        if self.s.r.incr(self._k("since_review")) < self.cfg.advice_every:
            return
        n = self._reliable_count()
        if n >= self.cfg.advice_min_results:
            self.s.r.set(self._k("since_review"), 0)
            self._defer("advise", f"review|{n}", scope="*")

    def _advice_evidence(self, scope: str, episode_id: str | None) -> dict | None:
        """What the LLM reads, assembled by code from the analysis agent's indexes: the reliable values of the
        candidates, by feature, the best ones, the failures by feature, the established knowledge, the agent's recent
        iterations (advice to one agent) and the advice already given to the same scope."""
        values = {k: json.loads(v) for k, v in self.s.r.hgetall(self.view.k_value).items()}
        cand = {k: v for k, v in values.items() if DOMAIN.candidate_issue(k) is None}
        if len(cand) < self.cfg.advice_min_results:
            return None
        vals = [v for v, _ in cand.values()]
        mean = statistics.fmean(vals)
        by_feat: dict[str, list[float]] = {}
        for k, (v, _) in cand.items():
            for f in DOMAIN.features(k):
                by_feat.setdefault(f, []).append(v)
        stats = {f: (statistics.fmean(vs), len(vs)) for f, vs in by_feat.items()}
        fails = {f: sum(self.s.r.scard(k) for k in self.s.r.scan_iter(self._k("fail", f, "*")))
                 for f in DOMAIN.feature_names}
        facts = [n for n in self.s.all("S4") if n.type == "fact" and active(self.s, n)]
        boundaries = {e["target"][5:] for n in facts if n.kind == "failure_boundary"
                      for e in self.g.outgoing(n.id, ["ABOUT"]) if e["target"].startswith("feat:")}
        top = sorted(cand.items(), key=lambda kv: -score(kv[1][0]))[:ADVICE_TOP]
        unit = f" {DOMAIN.unit}" if DOMAIN.unit else ""
        lines = [f"Team: {len(vals)} reliable results on candidate {DOMAIN.entities}, mean {mean:.4g}{unit}, best "
                 f"{max(vals, key=score):.4g}{unit}.",
                 f"{DOMAIN.feature.capitalize()}s by mean value of the team's reliable results (best first):"]
        lines += [f"- {f}: mean {m:.4g} (n={n}, failed computations={fails.get(f, 0)})"
                  for f, (m, n) in sorted(stats.items(), key=lambda kv: -score(kv[1][0]))]
        lines.append(f"{DOMAIN.feature.capitalize()}s not tried yet: "
                     + (", ".join(f for f in DOMAIN.feature_names if f not in stats) or "none"))
        lines += [f"Best {DOMAIN.entities}:"] + [f"- {k}: {v:.4g}" for k, (v, _) in top]
        if facts:
            lines += ["Established knowledge:"] + [f"- {n.text}" for n in facts]
        based_on = [oid for _, (_, oid) in top]
        best = max(vals, key=score)
        if scope != "*":
            eps = sorted((n for n in self.s.by_key("S2", scope) if n.type == "att"), key=lambda n: n.created_at)
            outs = [(e, episode_outcome(self.s, e)) for e in eps]
            lines.append(f"Recent iterations of the agent {scope} (its best result has not improved):")
            for e, out in outs[-ADVICE_RECENT:]:
                got = f"best {out['best']:.4g}" if out["best"] is not None else "no new reliable result"
                lines.append(f"- iteration {e.data.get('iteration')}: computed "
                             f"{', '.join(out['keys']) or 'nothing'}; {got}")
            mine = [out["best"] for _, out in outs if out["best"] is not None]
            best = max(mine, key=score) if mine else best     # the agent's own best: what it must beat
            based_on += [e.id for e, _ in outs[-ADVICE_RECENT:]]
        earlier = [g for g in self.s.all("S5") if g.data.get("problem_type") == "strategy"
                   and g.data.get("target") == scope][-3:]
        if earlier:
            lines += ["Advice already given (do not repeat it):"] + [f"- {g.text}" for g in earlier]
        computed = set(values) | self.s.r.smembers(self._k("failed_entities"))
        return {"text": "\n".join(lines), "mean": mean, "n": len(vals), "stats": stats, "boundaries": boundaries,
                "computed": computed, "best": best, "based_on": based_on}

    def _task_advise(self, p: dict) -> None:
        """Strategy advice: the LLM recommends from the evidence; code keeps what the numbers allow and writes a
        diagnosis (S3) with every recommendation, kept or rejected and why, and guidance (S5) for each kept one."""
        scope = p["scope"]
        ev = self._advice_evidence(scope, p.get("episode"))
        if ev is None:
            return
        ans = self._llm_json(ADVISE_STRATEGY, ev["text"])
        recs = ans.get("recommendations") if isinstance(ans.get("recommendations"), list) else []
        kept, rejected = [], []
        for r in recs:
            rec, why = self._check_advice(r, ev, scope) if isinstance(r, dict) else (None, "not an object")
            if rec is None:
                rejected.append({"recommendation": r, "why": why})
            elif len(kept) < ADVICE_MAX:
                kept.append(rec)
        # the same recommendation (same scope, action and features) is not created twice: the earlier guidance is
        # delivered again once every agent that received it has had its chance to follow it (assessed in its round)
        new, remind, waiting = [], [], []
        for rec in kept:
            ident = f"{scope}|{rec['action']}|{','.join(sorted(rec['features']))}"
            gid = self.s.r.hget(self._k("advice_identity"), ident)
            rec["identity"] = ident
            if gid is None or self.s.get(gid) is None:
                new.append(rec)
            elif self._had_its_chance(gid, scope):
                rec["reminded"] = gid
                remind.append(rec)
            else:
                rec["waiting"] = gid
                waiting.append(rec)
        self._stat("advice_proposed", len(recs))
        self._stat("advice_kept", len(kept))
        self._stat("advice_rejected", len(rejected))
        self._stat("advice_reminded", len(remind))
        rule = "stagnation" if scope != "*" else "strategy_review"
        what = (f"{scope} has not improved its best result for {self.cfg.advice_stagnation} iterations"
                if scope != "*" else f"review of the team's strategy after {ev['n']} reliable results")
        jid, created = self._judge("diagnosis", rule, p["key"], f"{what}: {len(kept)} recommendation(s) kept "
                                   f"({len(new)} new, {len(remind)} given again, {len(waiting)} still waiting for "
                                   f"their assessment), {len(rejected)} rejected by the checks", "observation",
                                   "strategy", judges=([p["episode"]] if p.get("episode") else [])
                                   + [r["reminded"] for r in remind], based_on=ev["based_on"],
                                   data={"recommendations": kept, "rejected": rejected})
        if not created:
            return
        for rec in new:
            gid = self._guide(rec["message"], "strategy", "hypothesis", [jid], scope, rec["check"])
            if gid:
                self.s.r.hset(self._k("advice_identity"), rec["identity"], gid)
        for rec in remind:
            self.s.remind_guidance(rec["reminded"], scope)

    def _had_its_chance(self, gid: str, scope: str) -> bool:
        """Every agent that received the guidance has been assessed on it in its current round."""
        got = self.s.deliveries(gid)
        agents = [scope] if scope != "*" else list(got)
        return bool(agents) and all(a in got and self.s.r.sismember(self._k("assessed"),
                                                                    self._assessment_key(gid, a)) for a in agents)

    def _check_advice(self, r: dict, ev: dict, scope: str) -> tuple[dict | None, str]:
        """A recommendation is kept only if the numbers allow it: a known action, features of the domain's
        vocabulary, example entities that are well-formed candidates not computed yet; a direction to abandon must
        have at least two results below the team's mean; a direction to explore or refine must not be ruled out by an
        established failure boundary or by k results below the team's mean, and refining needs results to refine."""
        action = str(r.get("action", "")).strip().lower()
        if action not in ADVICE_ACTIONS:
            return None, f"unknown action {action!r}"
        feats = [str(f) for f in (r.get("features") or []) if isinstance(f, str)]
        unknown = [f for f in feats if f not in DOMAIN.feature_names]
        if unknown:
            return None, f"unknown {DOMAIN.feature}(s): {', '.join(unknown)}"
        examples, dropped = [], []
        for x in r.get("examples") or []:
            k = DOMAIN.canonical(str(x))
            ok = DOMAIN.valid(k) and DOMAIN.candidate_issue(k) is None and k not in ev["computed"]
            (examples if ok else dropped).append(k)
        if action == "abandon":
            examples = []                        # nothing to compute in a direction to abandon
        if not feats and not examples:
            return None, f"names no {DOMAIN.feature} and no new candidate"
        facts = []
        for f in feats:
            m, n = ev["stats"].get(f, (None, 0))
            if action == "abandon":
                if n < 2 or score(m) >= score(ev["mean"]):
                    return None, f"{f}: not shown to be poorer than the team's mean (n={n})"
            else:
                if f in ev["boundaries"]:
                    return None, f"{f}: an established failure boundary rules it out"
                if action == "refine" and n == 0:
                    return None, f"{f}: no result to refine"
                if n >= self.cfg.promotion_k and score(m) < score(ev["mean"]):
                    return None, f"{f}: {n} results below the team's mean"
            facts.append(f"{DOMAIN.with_feature(f)}: mean {m:.4g} over {n}" if n else
                         f"{DOMAIN.with_feature(f)}: not tried yet")
        unit = f" {DOMAIN.unit}" if DOMAIN.unit else ""
        groups = " and ".join(DOMAIN.with_feature(f) for f in feats)
        verb = {"explore": f"explore {groups or 'new candidates'}", "abandon": f"stop proposing {groups}",
                "refine": f"refine around {groups or 'the best candidates'}"}[action]
        if examples:
            verb += f" (for instance {', '.join(examples[:3])})"
        reason = _as_text(r.get("reason")).strip().rstrip(".")
        message = (f"Strategy advice ({action}): {verb}." + (f" Reason: {reason}." if reason else "")
                   + f" Data: {'; '.join(facts) or 'no group statistics'}; team mean {ev['mean']:.4g}{unit} over "
                   f"{ev['n']} results.")
        check = {"advice": action, "prefer_features": feats if action != "abandon" else [],
                 "avoid_features": feats if action == "abandon" else [], "prefer_keys": examples[:3],
                 "baseline_best": ev["best"], "baseline_mean": ev["mean"],
                 "effective_if": "beats_best" if scope != "*" else "above_mean"}
        return {"action": action, "features": feats, "examples": examples[:3], "dropped_examples": dropped,
                "reason": reason, "message": message, "check": check}, ""

    def _advice_outcome(self, check: dict, keys: set, outcome: list[Node]) -> tuple:
        """Applied: the agent's next decision followed the advice (no entity with an abandoned feature; at least one
        with a recommended feature or one of the example entities). Effective: it broke the stagnation (a new best
        for advice to one agent) or brought results above the team's mean at the time of the advice."""
        if not keys:
            return None, None
        prefer, avoid = set(check.get("prefer_features") or []), set(check.get("avoid_features") or [])
        feats = [DOMAIN.features(k) for k in keys]
        if avoid:
            applied = not any(fs & avoid for fs in feats)
        else:
            applied = any(fs & prefer for fs in feats) or bool(set(check.get("prefer_keys") or []) & keys)
        vals = [o.data["value"] for o in outcome if o.kind == "value" and flag_of(self.s, o) is None
                and DOMAIN.candidate_issue(o.key) is None]
        if not applied or not vals:
            return applied, None
        if check.get("effective_if") == "beats_best":
            base = check.get("baseline_best")
            return applied, None if base is None else score(max(vals, key=score)) > score(base)
        return applied, score(statistics.fmean(vals)) > score(check["baseline_mean"])

    # ================================================================== provenance: what the agents read and wrote
    def _on_provenance(self, rec: dict) -> None:
        """A record of an agent's LLM call (Flowcept): its answer gives the agent's plan or conclusions (intent),
        and may use a result the memory holds as unreliable (consumption)."""
        if rec.get("subtype") != "llm_call":
            return
        meta = as_dict(rec.get("custom_metadata"))
        agent, node = meta.get("agent"), meta.get("node")
        answer = str(as_dict(rec.get("generated")).get("response") or "")
        if not agent or not answer:
            return
        t = as_float(rec.get("ended_at")) or time.time()
        if node in PLAN_NODES or node == "conclude":
            part = "conclusion" if node == "conclude" else "plan"
            key = self._k("intent", agent)
            self.s.r.rpush(key, json.dumps({"part": part, "t": t, "text": answer[:EXCERPT],
                                            "task": rec.get("task_id") or ""}))
            self.s.r.ltrim(key, -INTENT_KEPT, -1)
        if node != "tool_calling":           # proposing a computation again is not using its result
            self._consumed(agent, node, answer, rec)

    def _consumed(self, agent: str, node: str | None, answer: str, rec: dict) -> None:
        """An unreliable result used in an agent's answer: the agent is asked once to reassess what it drew from it.
        The memory knows the result is unreliable; only the provenance shows who used it, and where."""
        for spelling, oid in self.s.r.hgetall(self._k("flagged_spelling")).items():
            if not re.search(rf"(?<![{_SMILES_CHAR}]){re.escape(spelling)}(?![{_SMILES_CHAR}])", answer):
                continue
            o = self.s.get(oid)
            if o is None or not self.s.r.sadd(self._k("reassess"), f"{agent}|{oid}"):
                continue
            why = flag_of(self.s, o) or "not reliable"
            jid, _ = self._judge("diagnosis", "unreliable_result_used", f"{agent}|{oid}",
                                 f"{agent} used the unreliable result {o.text} in its {node or 'LLM'} answer ({why})",
                                 "observation", "data_quality", judges=[oid], based_on=[oid],
                                 prov=[{"task_id": rec.get("task_id"), "subtype": "llm_call"}])
            self._guide(f"Your {node or 'last'} answer uses the result {o.text}, which is not reliable ({why}). "
                        "Reassess what you concluded from it.", "data_quality", "observation", [jid], agent,
                        {"reassess_obs": [oid]})


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = Config.from_env()
    cfg.mode = "full"                            # the analysis agent is only started with the full memory
    store = MemoryStore.connect(cfg.redis_host, cfg.redis_port, cfg.namespace)
    store.set_goal(cfg.goal)
    source = make_source(cfg.redis_host, cfg.redis_port)
    if source is None:
        log.warning("Flowcept does not publish online: the analysis agent works from the memory only")
    Analyzer(store, cfg, source=source).run_forever()


if __name__ == "__main__":
    main()

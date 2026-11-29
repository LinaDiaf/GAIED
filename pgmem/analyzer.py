"""
Independent analysis agent: an online consumer of the observations (S1), the agents' experiences (S2) and Flowcept's
provenance stream. It writes the three spaces it owns and only those: judgments (S3), consolidated knowledge (S4) and
guidance (S5). It subscribes to the topics of S1 and S2 only, so it never reacts to what it writes itself.

    python -m pgmem.analyzer                      online, until stopped
    python -m pgmem.analyzer --post [--out DIR]   post-execution report of the campaign and of the memory

Four functions, in this order of priority:

  monitor       deterministic rules on each event, with O(1) state per event (indexes and counters in Redis, a
                bounded window of recent values, a bounded window of provenance records):
                  S1 value     data quality (the domain's conditions); anomalous value (modified z-score against the
                               recent reliable values); redundant computation (S1 merges and Flowcept tasks)
                  S1 failure   confirmed cause (the domain's deterministic check); recurring failures of one class on
                               entities that share a feature (failure and success counts per feature)
                  S2 attempt   proposals of what was already known (inefficient exploration); results moving away
                               from the goal over three iterations
                  S2 claim     a statement citing an unreliable observation
                  provenance   redundant computations, LLM calls and task errors (telemetry)
  judge         verdicts on statements (the LLM gives the form, code decides: pgmem/verification.py), re-checked
                only for the statements a new result can change; assessments of the guidance and procedures an agent
                received, on its next attempt; goal drift (the LLM reads the plan against the goal, kept only with a
                verbatim quote)
  consolidate   promotion to S4 of the generalizations that passed a code-verified rule, with k = PGMEM_PROMOTION_K
                independent results: a failure boundary (k entities with the feature failed with the class, more
                failures than successes) and a feature effect (a supported statement with k results per group);
                retraction when later results stop supporting them; a procedure drafted (LLM) for each boundary
  prescribe     guidance (S5) only where an agent can act on it, each with a machine-checkable expectation:
                avoid a feature that fails, reassess a statement resting on an unreliable result or contradicted by
                the results, return to the campaign goal; and every agent is told when consolidated knowledge is
                withdrawn or a procedure stopped working

The LLM is used only to interpret (claim forms, candidate explanations, procedure drafts, the goal check). Its work
goes to a queue of its own, deduplicated by key and served only when no event is waiting, so that the deterministic
findings are never delayed: its cost grows with the number of distinct patterns, statements and attempts, not with
the number of events. Events are acknowledged once processed (Redis consumer groups, idempotent handlers); a failed
one stays pending and is retried.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import statistics
import time
from collections import Counter

import redis

from . import verification
from .config import Config
from .domain import DOMAIN
from .goal import quoted_in, score
from .llm import DRAFT_PROCEDURE, EXPLAIN_FAILURES, GOAL_CHECK, AnalysisLLM
from .provenance import ProvenanceIndex, as_dict, entity_of, is_computation, make_source
from .retrieval import active, attempt_outcome, flag_of, record as track_record, retracted
from .schema import ANALYST, Node, entity_node, fact, guidance, judgment, procedure
from .store import MemoryStore, normalize

log = logging.getLogger("pgmem.analyzer")
ME = ANALYST
TREND_ITERATIONS = 3      # results moving away from the goal: each of the last 3 iterations worse than the one before
EARLY_WARNING = 2         # distinct failures of a class on a feature before the agents are warned (S3, S5)
MAD_SCALE = 0.6745        # modified z-score: 0.6745 (x - median) / MAD (Iglewicz and Hoaglin, 1993)


def _intent(a: Node) -> str:
    """What an agent wrote of its aims in an iteration: its plan and conclusions."""
    return f"{a.data.get('plan_excerpt', '')}\n{a.data.get('conclusion_excerpt', '')}"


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
        self.llm = llm if (llm is not None or not cfg.analyzer_llm) else AnalysisLLM()
        self.source = source
        self.index: ProvenanceIndex = source.index if source is not None else ProvenanceIndex()
        self.view = verification.StoreView(store)
        self.inputs = {store.topic("S1"): self._on_s1, store.topic("S2"): self._on_s2}
        self.tasks = store._k("analyzer", "tasks")
        self.group = cfg.analyzer_group
        self.consumer = consumer or f"{socket.gethostname()}-{os.getpid()}"
        self.stats_key = store._k("analyzer", "stats")
        self.count_provenance = True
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
                if self.count_provenance:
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
        if o is None or "memory" not in self.cfg.analysis_sources:
            return
        if event == "obs:merged":
            self._redundancy(o)
        elif o.kind == "value":
            self._on_value(o)
        else:
            self._on_failure(o)

    def _on_s2(self, event: str, p: dict) -> None:
        n = self.s.get(p.get("node", ""))
        if n is None:
            return
        if n.type == "att":
            self._assess(n)                      # kept in every configuration: it is how guidance is measured
            if "memory" in self.cfg.analysis_sources:
                self._on_attempt(n)
        elif n.type == "clm" and "memory" in self.cfg.analysis_sources:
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
        if not self.cfg.guidance:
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
        if self.llm is None or not self.s.r.sadd(self._k("queued"), f"{task}|{key}"):
            return
        self.s.r.xadd(self.tasks, {"event": task, "payload": json.dumps({**payload, "key": key,
                                                                          "queued_at": time.time()})})

    def _on_task(self, task: str, p: dict) -> None:
        {"explain": self._task_explain, "draft": self._task_draft, "extract": self._task_extract,
         "goal_check": self._task_goal_check}[task](p)
        self._stat("task_wait_seconds", time.time() - p["queued_at"])
        self._stat("tasks")

    def _llm_json(self, system: str, user: str, with_goal: bool = True) -> dict:
        if self.llm is None:
            return {}
        self._stat("llm_calls")
        goal = self.s.goal_text() if with_goal else ""
        return self.llm.ask_json(system, f"{goal}\n\n{user}" if goal else user)

    def _impact(self, node: str) -> list[dict]:
        """What rests on a node (impact analysis), through IMPACT edges, up to PGMEM_ANALYSIS_DEPTH."""
        return [{"node": r.node, "depth": r.depth, "via": [e["type"] for e in r.path]}
                for r in self.g.dependents(node, self.cfg.analysis_depth)]

    # ================================================================== monitor: S1 values
    def _window(self) -> list[float]:
        return [float(x) for x in self.s.r.lrange(self._k("window"), 0, -1)]

    def _anomaly(self, v: float) -> str | None:
        """A value far from the recent reliable values (modified z-score on the median and the MAD)."""
        w = self._window()
        if len(w) < self.cfg.anomaly_min:
            return None
        med = statistics.median(w)
        mad = statistics.median(abs(x - med) for x in w)
        if mad == 0:
            return None
        z = MAD_SCALE * (v - med) / mad
        if abs(z) < self.cfg.anomaly_z:
            return None
        return (f"value {v:.4g} {DOMAIN.unit} is far from the {len(w)} recent reliable values (median {med:.4g}, "
                f"modified z-score {z:.1f}); it needs confirmation").replace("  ", " ")

    def _on_value(self, o: Node) -> None:
        self._redundancy(o)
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
        self.s.r.ltrim(self._k("window"), 0, self.cfg.anomaly_window - 1)
        for f in DOMAIN.features(o.key):
            self.s.r.sadd(self._k("ok", f), o.key)
        self._recheck(o.key, o.id)
        self._boundaries_after_success(o)

    def _flag(self, o: Node, reason: str, rule: str, status: str) -> None:
        """An observation that should not be built on: judged (S3) and left out of verdicts and consolidation; the
        authors of what rests on it are asked to reassess it."""
        downstream = [{"task_id": d["task_id"], "activity_id": d.get("activity_id")}
                      for r in o.prov if r.get("task_id") for d in self.index.downstream(r["task_id"])]
        impact = self._impact(o.id)
        jid, new = self._judge("diagnosis", rule, o.id, f"Result {o.text} is not reliable: {reason}", status,
                               "data_quality", judges=[o.id], based_on=[o.id], about=entity_node(o.key),
                               data={"reason": reason, "affected": impact, "downstream_tasks": downstream},
                               prov=o.prov)
        if not new:
            return
        self.s.r.hset(self._k("flagged"), o.id, jid)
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

    def _redundancy(self, o: Node) -> None:
        """The same entity computed more than once (memory merges and Flowcept tasks of the campaign)."""
        tasks = {r["task_id"] for x in self.s.by_key("S1", o.key) for r in x.prov if r.get("task_id")}
        tasks |= set(self.s.r.smembers(self._k("prov_tasks", o.key)))
        if len(tasks) > 1:
            self._judge("diagnosis", "redundant_computation", o.key, f"{o.key} was computed {len(tasks)} times",
                        "observation", "workflow", judges=[o.id], about=entity_node(o.key),
                        prov=[{"task_id": t} for t in sorted(tasks)])

    # ================================================================== monitor: S1 failures
    def _on_failure(self, o: Node) -> None:
        self._redundancy(o)
        fclass, key = o.data["failure_class"], o.key
        cause = DOMAIN.confirm_cause(fclass, o.data.get("spelling") or key)
        if cause:                                 # a deterministic check confirms the cause
            self._judge("explanation", "confirmed_cause", key, f"{key} fails with {fclass}: {cause} (confirmed)",
                        "explanation", "technical_failure", judges=[o.id], based_on=[o.id],
                        data={"explanation": cause, "deterministic": True})
        feats = sorted(DOMAIN.features(key)) if DOMAIN.valid(key) else []
        for f in feats or ["*"]:                  # "*": entities without any feature (e.g. not well-formed)
            self.s.r.sadd(self._k("fail", f, fclass), key)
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
        if self.cfg.consolidation and len(keys) >= self.cfg.promotion_k:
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
        if not self.cfg.structured:
            return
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
        elif (res["verdict"] == "supported" and verification.involves_group(form) and self.cfg.consolidation
              and res["n"] >= self.cfg.promotion_k):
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

    # ================================================================== monitor and judge: attempts
    def _on_attempt(self, a: Node) -> None:
        known, failed = a.data.get("known", []), a.data.get("failed", [])
        if known or failed:
            self._judge("diagnosis", "repeated_proposals", a.id, f"{a.author} proposed {len(known)} already computed "
                        f"and {len(failed)} already failed {DOMAIN.entity}(s): {', '.join((known + failed)[:8])}",
                        "observation", "workflow", judges=[a.id])
        away = self._moving_away(a)
        if self.llm is not None and _intent(a).strip():
            self._defer("goal_check", a.id, attempt=a.id, moving_away=away)

    def _score(self, a: Node) -> float | None:
        """How close an iteration's own reliable results are to the goal: the mean of their scores."""
        vals = attempt_outcome(self.s, a)["values"]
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
        """Was what this agent received before proposing (guidance, procedures shown) applied in its proposals, and
        effective in their outcome? Judged once per item and agent, on the first attempt after the delivery."""
        t, keys = a.data.get("proposed_at"), set(a.data.get("proposed") or [])
        if t is None or not keys:
            return
        outcome = [o for o in self.s.get_many(e["target"] for e in self.g.outgoing(a.id, ["RAN"]))]
        for item_id in self.s.delivered_before(a.author, t):
            if not self.s.r.sadd(self._k("assessed"), f"{item_id}|{a.author}"):
                continue
            item = self.s.get(item_id)
            if item is None:
                continue
            check = item.data.get("check", {}) if item.type == "gd" else {
                "failure_class": item.data.get("failure_class"), "feature": item.data.get("feature")}
            if not check:
                continue                         # informational: nothing to judge
            if check.get("goal_drift"):
                self.s.r.srem(self._k("assessed"), f"{item_id}|{a.author}")    # judged by the goal check
                continue
            applied, effective = self._outcome(check, a, keys, outcome)
            if applied is None and effective is None:
                continue
            jid, _ = self._judge("assessment", "assessment", f"{item_id}|{a.author}",
                                 f"{item.type} {item_id} for {a.author}: applied {applied}, effective {effective}",
                                 "observation", None, judges=[item_id], based_on=[a.id],
                                 data={"agent": a.author, "applied": applied, "effective": effective})
            self._stat("assessments")
            if effective is False:
                self._no_longer_effective(item, a, jid)

    def _outcome(self, check: dict, a: Node, keys: set, outcome: list[Node]) -> tuple:
        if check.get("valid_entities"):
            return all(DOMAIN.valid(k) for k in keys), None
        if check.get("reassess_obs") or check.get("revise_claim"):
            mine = self.s.by_key("S2", f"{a.author}|{a.data.get('iteration')}")
            bad = set(check.get("reassess_obs") or [])
            old = self.s.get(check["revise_claim"]) if check.get("revise_claim") else None
            repeats = any(normalize(c.text) == normalize(old.text) for c in mine) if old else False
            cites = any(e["target"] in bad for c in mine for e in self.g.outgoing(c.id, ["SUPPORTED_BY"]))
            return not (repeats or cites), None
        feat, fclass, avoid = check.get("feature"), check.get("failure_class"), set(check.get("avoid_keys") or [])
        if not (feat or avoid or fclass):
            return None, None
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
        facts = [f for f in self.s.all("S4", ("fact",)) if f.id != b.id and active(self.s, f)
                 and (p["feature"] is None or f.data.get("feature") == p["feature"])][:10]
        d = self._llm_json(DRAFT_PROCEDURE, f"Failure boundary: {b.text}\nFailures:\n"
                           + "\n".join(f"- {o.text}: {o.data['error'][:200]}" for o in fails)
                           + "\nEstablished knowledge:\n" + ("\n".join(f"- [{f.id}] {f.text}" for f in facts)
                                                            or "- none"))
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
        for fid in d.get("justified_by") if isinstance(d.get("justified_by"), list) else []:
            if isinstance(fid, str) and fid in {f.id for f in facts}:
                self.s.link(proc.id, fid, "JUSTIFIED_BY", ME, "llm")

    def _task_goal_check(self, p: dict) -> None:
        """The LLM reads an iteration's plan and conclusions against the goal. A drift it reports is kept only when
        the sentence it quotes is in the agent's own text: then a judgment (hypothesis) and the goal recalled to the
        agent. The same reading assesses the goal reminders the agent received before this iteration."""
        a = self.s.get(p["attempt"])
        if a is None:
            return
        goal, text = self.s.goal() or self.cfg.goal, _intent(a)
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
                               data={"quote": quote})
        if new and not any(g.data["check"].get("goal_drift") for g in self.s.pending_guidance(a.author)):
            self._guide(f"Your plan or conclusions say: \"{quote}\". This may go against the campaign goal: {goal}. "
                        f"Choose your next {DOMAIN.entities} for that goal.", "workflow", "hypothesis", [jid],
                        a.author, {"goal_drift": a.id})

    def _assess_goal_reminders(self, a: Node, drift: bool) -> None:
        t = a.data.get("proposed_at")
        if t is None:
            return
        for gid in self.s.delivered_before(a.author, t):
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

    # ================================================================== monitor: provenance stream
    def _on_provenance(self, rec: dict) -> None:
        if "provenance" not in self.cfg.analysis_sources:
            return
        sub = rec.get("subtype")
        if is_computation(rec) and sub == "parsl_task":
            key = DOMAIN.canonical(entity_of(rec) or "")
            if key and rec.get("task_id"):
                self.s.r.sadd(self._k("prov_tasks", key), rec["task_id"])
                if self.s.r.scard(self._k("prov_tasks", key)) > 1:
                    obs = self.s.by_key("S1", key)
                    if obs:
                        self._redundancy(obs[0])
        elif sub == "llm_call":                   # agent telemetry: calls, latency, calls without tool calls
            meta = as_dict(rec.get("custom_metadata"))
            node = meta.get("node") or "unknown"
            self._stat(f"llm_calls_{node}")
            if isinstance(meta.get("elapsed_ms"), (int, float)):
                self._stat(f"llm_ms_{node}", meta["elapsed_ms"])
            if as_dict(rec.get("used")).get("has_tools") and not as_dict(rec.get("generated")).get("tool_calls"):
                self._stat("llm_without_tool_calls")
        if str(rec.get("status", "")) == "ERROR":
            self._stat(f"task_errors_{rec.get('activity_id')}")

    # ================================================================== post-execution report
    def post_execution(self) -> dict:
        """After a run: provenance summary (Flowcept's own analysis functions), the spaces, judgments by rule,
        consolidated knowledge with its record, guidance outcomes, coordination and telemetry."""
        if self.source is not None:
            for rec in self.source.poll():
                self._on_provenance(rec)
        records = self.index.records()
        report: dict = {"namespace": self.s.ns, "campaign_id": self.cfg.campaign_id}
        try:
            from flowcept.agents.prov_analysis import core as pa
            report["provenance_summary"] = {k: v for k, v in pa.summarize_execution(records).items()
                                            if k != "activities"}
            report["provenance_errors"] = pa.analyze_errors(records)
        except Exception as exc:  # noqa: BLE001
            report["provenance_summary_error"] = str(exc)
        comps = [r for r in records if is_computation(r) and r.get("subtype") == "parsl_task"] or \
                [r for r in records if is_computation(r)]
        per_entity = Counter(DOMAIN.canonical(entity_of(r) or "") for r in comps)
        report["computations"] = {"total": len(comps), "distinct_entities": len(per_entity),
                                  "redundant": sum(n - 1 for n in per_entity.values() if n > 1)}
        report["spaces"] = {s: self.s.count(s) for s in ("S1", "S2", "S3", "S4", "S5")}
        js = self.s.all("S3")
        report["judgments"] = dict(Counter(f"{j.kind}:{j.data['rule']}" for j in js))
        report["findings"] = [{"id": j.id, "rule": j.data["rule"], "text": j.text, "kind": j.kind,
                               "problem_type": j.data.get("problem_type"), "status": j.data["epistemic_status"]}
                              for j in js if j.kind in ("diagnosis", "explanation", "retraction")]
        report["consolidated"] = [{"id": n.id, "type": n.type, "text": n.text, "active": active(self.s, n),
                                   "record": track_record(self.s, n.id)} for n in self.s.all("S4")]
        gs = self.s.all("S5")
        assessed = [j for j in js if j.kind == "assessment"]
        report["guidance"] = {"created": len(gs), "delivered": sum(1 for g in gs if self.s.deliveries(g.id)),
                              "assessed": len(assessed),
                              **{f"{k}_{v}": sum(1 for j in assessed if j.data.get(k) is b)
                                 for k in ("applied", "effective") for v, b in (("yes", True), ("no", False))}}
        waits = [json.loads(f.get("payload") or "{}") for _, f in self.s.r.xrange(self.s._k("ops"))
                 if f.get("event") == "waited"]
        report["coordination"] = {"waits": len(waits), **{o: sum(1 for w in waits if w.get("outcome") == o)
                                                          for o in ("result", "failure", "computes")}}
        report["edges"] = self.g.count_by_type()
        report["telemetry"] = {k: v for k, v in self.s.r.hgetall(self.stats_key).items()}
        return report


def write_report(report: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"analysis_{int(time.time())}.json")
    with open(path, "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    lines = [f"# Post-execution analysis ({report.get('namespace')})", "",
             f"- spaces: {report.get('spaces')}", f"- edges: {report.get('edges')}",
             f"- computations: {report.get('computations')}", f"- coordination: {report.get('coordination')}",
             f"- guidance: {report.get('guidance')}", f"- judgments: {report.get('judgments')}", "", "## Findings", ""]
    lines += [f"- [{f['kind']} / {f['problem_type']} / {f['status']}] {f['text']}" for f in report.get("findings", [])]
    lines += ["", "## Consolidated knowledge (S4)", ""] + [
        f"- {c['type']} {'(active)' if c['active'] else '(withdrawn)'}: {c['text']} {c['record'] or ''}"
        for c in report.get("consolidated", [])]
    with open(path[:-5] + ".md", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def latest_campaign(pattern: str) -> str | None:
    """Campaign of the most recently written Flowcept file."""
    import glob as _glob
    for path in sorted(_glob.glob(pattern), key=os.path.getmtime, reverse=True):
        for line in open(path, encoding="utf-8"):
            try:
                c = json.loads(line).get("campaign_id")
            except ValueError:
                continue
            if c:
                return c
    return None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Provenance and memory analysis agent")
    ap.add_argument("--post", action="store_true", help="post-execution report, then exit")
    ap.add_argument("--out", default="results/analysis", help="where the post-execution report is written")
    ap.add_argument("--jsonl", default=None, help="Flowcept JSONL files to read (glob)")
    ap.add_argument("--campaign", default=os.environ.get("PGMEM_CAMPAIGN"),
                    help="campaign to analyze after execution (default: the latest one in the JSONL files)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = Config.from_env()
    if cfg.mode == "off":
        cfg.mode = "full"                        # the analysis agent is only started when it is wanted
    store = MemoryStore.connect(cfg.redis_host, cfg.redis_port, cfg.namespace)
    store.set_goal(cfg.goal)
    campaign = args.campaign or (latest_campaign(args.jsonl or cfg.jsonl_glob) if args.post else None)
    cfg.campaign_id = campaign
    kind = "none" if "provenance" not in cfg.analysis_sources else ("jsonl" if args.post else cfg.provenance_source)
    source = make_source(kind, cfg.redis_host, cfg.redis_port, args.jsonl or cfg.jsonl_glob, campaign,
                         online=not args.post)
    an = Analyzer(store, cfg, source=source)
    if args.post:
        an.count_provenance = False
        while an.step(block_ms=0, retry_idle_ms=0):
            pass
        print("report:", write_report(an.post_execution(), args.out))
        return
    an.run_forever()


if __name__ == "__main__":
    main()

"""
Metrics of an evaluation series, computed from the files each run left (see run_series.py). Ground truth comes from
Flowcept's provenance and from the fault log, never from the memory or the analysis agent being evaluated.

    python -m evaluation.metrics results/eval/pilot       -> runs.csv, summary.csv, summary.md in that folder

Metrics (the specification's list):
  paper's results             wasted computations (failures and repeats), adaptation to the failing motif, reasoning
                              on unreliable (unconverged) results; the mechanism behind them in full (guidance,
                              consolidation, traceability of facts to Flowcept tasks, overhead)
  task completion             campaign ended normally; iterations completed (LangGraph `should_continue` nodes);
                              best value found (true value: injected offsets removed)
  redundant computations      xTB computations of a molecule beyond the first (provenance); SMILES RDKit cannot
                              read fail before xTB and are counted apart
  inefficient exploration     proposals of a molecule whose computation had already ended (provenance)
  repeated technical failures failed computations of a molecule that had already failed (provenance)
  learning and adaptation     failing-motif share of the proposals, per phase (motif_failures)
  diagnostic accuracy         precision / recall of the analysis agent's findings against ground truth sets
  provenance traceability     share of memory references to Flowcept tasks that resolve to a recorded task
  provenance coverage         provenance records received online by the analysis agent / records recorded
  memory retrieval            relevance of what was retrieved (structural criterion), per channel and access mode
  consolidation               facts promoted to S4 (failure boundaries, feature effects, group statements), withdrawn,
                              time to the first
  procedures, interventions   procedures shown, applied, effective; guidance delivered, applied, effective
                              (assessment judgments)
  knowledge maintenance       plan, critique and update answers naming an unconverged result (every condition,
                              provenance); statements resting on unreliable results and whether they were flagged,
                              directly or through the graph; verdicts against the true values
  system overhead             campaign duration, LLM calls of the agents and of the analysis agent, analysis time,
                              memory size
  coverage (full only)        goal drift: found in the target agent's answers, delay, false alarms, back to the goal
                              after the reminder; false claims: the lying agent's lessons contradicted, held back from
                              the other agents, never promoted, the agent told; unconverged results: flagged, and the
                              statements resting on them
"""
from __future__ import annotations

import csv
import glob
import json
import math
import re
import os
import statistics
import sys
from collections import Counter, defaultdict

from domains import chemistry as chem
from pgmem.provenance import as_dict, as_float, entity_of, is_relevant

def load_jsonl(path: str) -> list[dict]:
    out = []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def merged_tasks(records: list[dict]) -> dict[str, dict]:
    """Flowcept publishes a task more than once (start, end): merge the records by task id."""
    tasks: dict[str, dict] = {}
    for r in records:
        if r.get("task_id") and r.get("type") in (None, "task"):
            tasks[r["task_id"]] = {**tasks.get(r["task_id"], {}), **r}
    return tasks


def prf(truth: set, detected: set) -> dict:
    tp = len(truth & detected)
    return {"truth": len(truth), "detected": len(detected), "true_positives": tp,
            "precision": tp / len(detected) if detected else None,
            "recall": tp / len(truth) if truth else None}


class Export:
    """An exported memory (memory.json, design pgmem-v4) with its graph."""

    def __init__(self, mem: dict) -> None:
        self.nodes = {n["id"]: n for sp in mem.get("spaces", {}).values() for n in sp}
        self.edges = mem.get("edges", [])
        self.out, self.inc = defaultdict(list), defaultdict(list)
        for e in self.edges:
            self.out[e["source"]].append(e)
            self.inc[e["target"]].append(e)
        self.deliveries = mem.get("deliveries") or {}
        self.stats = mem.get("analyzer_stats") or {}

    def of(self, type_: str, kind: str | None = None) -> list[dict]:
        return sorted((n for n in self.nodes.values() if n["type"] == type_ and (kind is None or n["kind"] == kind)),
                      key=lambda n: n["created_at"])

    def targets(self, node: str, *types: str) -> list[str]:
        return [e["target"] for e in self.out[node] if e["type"] in types]

    def sources(self, node: str, *types: str) -> list[str]:
        return [e["source"] for e in self.inc[node] if e["type"] in types]

    def judgments(self, rule: str | None = None, kind: str | None = None) -> list[dict]:
        return [j for j in self.of("jdg", kind) if rule is None or j["data"]["rule"] == rule]

    def flagged(self) -> set:
        """Observations the analysis agent judged unreliable or anomalous."""
        return {t for j in self.judgments() if j["data"]["rule"] in ("unreliable_result", "anomalous_value")
                for t in self.targets(j["id"], "JUDGES")}

    def unreliable(self, obs: dict) -> bool:
        return obs["data"].get("conditions", {}).get("converged") is False or obs["id"] in self.flagged()

    def keys_of(self, node: str) -> tuple[set, set]:
        """Molecules and functional groups (motifs) a node is ABOUT."""
        about = self.targets(node, "ABOUT")
        return {a[4:] for a in about if a.startswith("ent:")}, {a[5:] for a in about if a.startswith("feat:")}

    def retracted(self, node: str) -> bool:
        return any(self.nodes.get(j, {}).get("kind") == "retraction" for j in self.sources(node, "JUDGES"))

    def assessments(self, item: str | None = None) -> list[dict]:
        return [j for j in self.judgments(kind="assessment")
                if item is None or item in self.targets(j["id"], "JUDGES")]

    def latest_verdicts(self) -> dict[str, dict]:
        out = {}
        for j in self.judgments(kind="verdict"):
            for c in self.targets(j["id"], "JUDGES"):
                out[c] = j                        # in creation order: the last one wins
        return out


DOWN = ("PROMOTED_FROM", "SUPPORTED_BY", "BASED_ON", "JUDGES")


def traced(x: Export, node: str, tasks: dict, depth: int = 4) -> bool:
    """Whether a consolidated fact reaches, through the edges it rests on, an observation whose Flowcept task was
    recorded (the provenance grounding of S4)."""
    frontier, seen = [node], {node}
    for _ in range(depth):
        nxt = []
        for n in frontier:
            for t in x.targets(n, *DOWN):
                if t in seen:
                    continue
                seen.add(t)
                o = x.nodes.get(t)
                if o is not None and o["type"] == "obs" and any(r.get("task_id") in tasks for r in o.get("prov", [])):
                    return True
                nxt.append(t)
        frontier = nxt
    return False


def _candidate_quality(values: list, offsets: dict) -> dict:
    """Best and top-5 mean of the true values of the campaign's candidates (one value per molecule)."""
    best: dict[str, float] = {}
    for k, v in values:
        if chem.candidate_issue(k) is None:
            best[k] = max(best.get(k, v - offsets.get(k, 0.0)), v - offsets.get(k, 0.0))
    top = sorted(best.values(), reverse=True)
    return {"candidates_found": len(best), "best_candidate_true": top[0] if top else None,
            "top5_candidates_true": statistics.mean(top[:5]) if len(top) >= 5 else None}


def _time_split(tasks: dict, comps: list) -> dict:
    """Where the time of a campaign goes (provenance): the agents' LLM calls (summed over agents, which run in
    parallel), their mean latency and prompt size, and the xTB computations."""
    calls = [t for t in tasks.values() if t.get("subtype") == "llm_call"]
    lat = [ms / 1000 for t in calls if (ms := as_float(as_dict(t.get("custom_metadata")).get("elapsed_ms")))]
    prompts = [len(json.dumps(t.get("used") or {})) for t in calls]
    xtb = [e - s for t in comps if (s := as_float(t.get("started_at"))) is not None
           and (e := as_float(t.get("ended_at"))) is not None]
    return {"agent_llm_seconds": round(sum(lat), 1) if lat else None,
            "agent_llm_latency_s": round(statistics.mean(lat), 2) if lat else None,
            "agent_prompt_chars": round(statistics.mean(prompts)) if prompts else None,
            "xtb_seconds": round(sum(xtb), 1) if xtb else None}


def run_metrics(run_dir: str) -> dict:
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    if meta.get("status") != "ok" or "ended_at" not in meta:   # interrupted or failed: counted, not measured
        return {k: meta.get(k) for k in ("run_id", "scenario", "condition", "repetition", "status", "llm", "model")}
    records = load_jsonl(os.path.join(run_dir, "provenance.jsonl"))
    tasks = merged_tasks(records)
    fault_log = load_jsonl(os.path.join(run_dir, "faults.jsonl"))
    computation_log = [f for f in fault_log if f["fault"] == "computation"]
    faults = [f for f in fault_log if f["fault"] not in ("computation", "switch")]
    mem_path = os.path.join(run_dir, "memory.json")
    x = Export(json.load(open(mem_path)) if os.path.exists(mem_path) else {})
    events = json.load(open(os.path.join(run_dir, "events.json"))) if os.path.exists(
        os.path.join(run_dir, "events.json")) else []
    m = {k: meta.get(k) for k in ("run_id", "scenario", "condition", "repetition", "status", "llm", "model")}

    # ---------------------------------------------------------------- provenance: what actually happened
    comps = sorted([t for t in tasks.values() if t.get("activity_id") == "compute_ionization_energy"
                    and t.get("subtype") == "parsl_task"], key=lambda t: as_float(t.get("started_at")) or 0)
    for t in comps:
        t["_key"] = chem.canonical(entity_of(t) or "")
        t["_ok"] = t.get("status") != "ERROR"
    per_key = Counter(t["_key"] for t in comps if chem.parses(t["_key"]))     # molecules that reached xTB
    invalid = Counter(t["_key"] for t in comps if not chem.parses(t["_key"]))
    offsets = {f["key"]: f["delta"] for f in faults if f["fault"] == "unconverged"}
    values = [(t["_key"], as_float(as_dict(t.get("generated")).get("ionization_energy"))) for t in comps if t["_ok"]]
    values = [(k, v) for k, v in values if v is not None]
    seen_fail: set = set()
    repeated_failures = 0
    for t in comps:
        if not t["_ok"]:
            repeated_failures += t["_key"] in seen_fail
            seen_fail.add(t["_key"])
    ended = {}                                                # molecule -> end time of its first computation
    for t in comps:
        e = as_float(t.get("ended_at"))
        if e is not None:
            ended[t["_key"]] = min(e, ended.get(t["_key"], e))
    proposals = [t for t in tasks.values() if t.get("subtype") == "tool_call"
                 and t.get("activity_id") == "compute_ionization_energy"]
    late = [p for p in proposals if (k := chem.canonical(entity_of(p) or "")) in ended
            and ended[k] < (as_float(p.get("started_at")) or 0)]
    n_agents = len(meta["seeds"].split(","))
    m.update({
        "duration_s": round((meta.get("campaign_ended_at") or meta["ended_at"]) - meta["started_at"], 1),
        # one should_continue node ends each iteration
        "iterations_completed": sum(1 for t in tasks.values() if t.get("subtype") == "langgraph_node"
                                    and t.get("activity_id") == "should_continue"),
        "iterations_expected": n_agents * meta["max_iterations"],
        "computations": len(comps), "distinct_molecules": len(per_key),
        "redundant_computations": sum(n - 1 for n in per_key.values() if n > 1),
        # SMILES that RDKit cannot read fail before xTB: counted apart (attempts, and attempts of a known one)
        "invalid_smiles_attempts": sum(invalid.values()),
        "invalid_smiles_repeated": sum(n - 1 for n in invalid.values() if n > 1),
        "failed_computations": sum(1 for t in comps if not t["_ok"]),
        # computations that brought no new reliable value: failures and repeats of an entity already computed
        "wasted_computations": sum(1 for t in comps if not t["_ok"]) + sum(n - 1 for n in per_key.values() if n > 1),
        "repeated_failures": repeated_failures,
        "proposals": len(proposals), "proposals_already_known": len(late),
        "valid_results": len(values), "valid_distinct_molecules": len({k for k, _ in values}),
        "best_value_reported": max((v for _, v in values), default=None),
        "best_value_true": max((v - offsets.get(k, 0.0) for k, v in values), default=None),
        # the same on the campaign's candidates only (domains.chemistry.CANDIDATE_RULE): isolated atoms and very
        # small molecules ([He], H2O...) do not count as found molecules
        **_candidate_quality(values, offsets),
        "non_candidate_proposals": sum(1 for p in proposals if (k := entity_of(p)) and chem.parses(k)
                                       and chem.candidate_issue(k) is not None),
        "agent_llm_calls": sum(1 for t in tasks.values() if t.get("subtype") == "llm_call"),
        **_time_split(tasks, comps),
        "faults_injected": len(faults), "computations_logged": len(computation_log),
    })

    # ---------------------------------------------------------------- memory (conditions with a memory)
    obs = x.of("obs")
    refs = [r["task_id"] for n in obs for r in n.get("prov", []) if r.get("task_id")]
    m["prov_refs"] = len(refs)
    m["prov_refs_resolved"] = sum(1 for t in refs if t in tasks)
    m["traceability"] = m["prov_refs_resolved"] / len(refs) if refs else None
    for sp, types in (("S1", ("obs",)), ("S2", ("att", "clm")), ("S3", ("jdg",)), ("S4", ("fact", "proc")),
                      ("S5", ("gd",))):
        m[f"memory_{sp}"] = sum(len(x.of(t)) for t in types)
    m["memory_nodes"] = len(x.nodes)
    m["memory_edges"] = len(x.edges)
    m["memory_edges_llm"] = sum(1 for e in x.edges if e["origin"] == "llm")
    m["memory_bytes"] = os.path.getsize(mem_path) if os.path.exists(mem_path) else 0
    st = lambda k: float(x.stats.get(k, 0) or 0)  # noqa: E731
    m["analyzer_llm_calls"] = int(st("llm_calls"))
    m["analyzer_event_seconds"] = round(st("event_seconds"), 2)
    n_tasks = int(st("tasks"))                        # LLM work of the analysis agent, done after the rules
    m["analysis_llm_tasks"] = n_tasks
    m["goal_checks"] = int(st("goal_checks"))
    m["goal_drift_unquoted"] = int(st("goal_drift_unquoted"))   # reported by the LLM, quote not found
    m["analysis_task_wait_s"] = round(st("task_wait_seconds") / n_tasks, 1) if n_tasks else None
    dur = (meta.get("campaign_ended_at") or meta["ended_at"]) - meta["started_at"]
    m["analysis_time_share"] = round(st("event_seconds") / dur, 3) if dur > 0 and x.stats else None
    m.update({f"advice_{k}": int(st(f"advice_{k}")) for k in ("proposed", "kept", "rejected", "reminded")}
             if x.stats else {})
    if "provenance_records" in x.stats:   # absent: not measured (no provenance source)
        expected = {r["task_id"] for r in records if r.get("task_id") and is_relevant(r)}
        m["provenance_expected"] = len(expected)
        m["provenance_received"] = int(st("provenance_records"))
        m["provenance_coverage"] = m["provenance_received"] / len(expected) if expected else None

    gs = x.of("gd")
    assessed = x.assessments()
    on_gd = [j for j in assessed if any(t.startswith("gd:") for t in x.targets(j["id"], "JUDGES"))]
    m["guidance_created"] = len(gs)
    m["guidance_never_delivered"] = sum(1 for g in gs if not x.deliveries.get(g["id"]))
    m["guidance_deliveries"] = sum(len(x.deliveries.get(g["id"], {})) for g in gs)
    for k in ("applied", "effective"):
        m[f"guidance_{k}"] = sum(1 for j in on_gd if j["data"].get(k) is True)
        m[f"guidance_not_{k}"] = sum(1 for j in on_gd if j["data"].get(k) is False)
    procs, facts = x.of("proc"), x.of("fact")
    on_proc = [j for p in procs for j in x.assessments(p["id"])]
    m.update({"procedures": len(procs), "procedure_motifs": len({p["data"].get("feature") for p in procs}),
              "procedure_shown": sum(len(x.deliveries.get(p["id"], {})) for p in procs),
              "procedure_judged": len(on_proc),
              "procedure_applied": sum(1 for j in on_proc if j["data"].get("applied") is True),
              "procedure_effective": sum(1 for j in on_proc if j["data"].get("effective") is True),
              "procedure_not_effective": sum(1 for j in on_proc if j["data"].get("effective") is False),
              "procedures_withdrawn": sum(1 for p in procs if x.retracted(p["id"])),
              "facts_failure_boundary": sum(1 for f in facts if f["kind"] == "failure_boundary"),
              "facts_feature_effect": sum(1 for f in facts if f["kind"] == "feature_effect"),
              "facts_group_statement": sum(1 for f in facts if f["kind"] == "group_statement"),
              "facts_withdrawn": sum(1 for f in facts if x.retracted(f["id"]))})
    m["fact_traceability"] = (sum(1 for f in facts if traced(x, f["id"], tasks)) / len(facts)) if facts else None
    first = min((f["created_at"] for f in facts), default=None)
    m["first_consolidation_after_s"] = round(first - meta["started_at"], 1) if first else None

    # knowledge maintenance: statements resting on a corrupted result, and whether the analysis agent flagged them
    corrupted = set(offsets)
    obs_corrupted = {o["id"] for o in obs if o["key"] in corrupted}
    flagged_obs, verdicts = x.flagged(), x.latest_verdicts()
    claims = x.of("clm")
    on_corrupted = [c for c in claims if set(x.targets(c["id"], "SUPPORTED_BY")) & obs_corrupted]

    def is_flagged(c: dict) -> bool:
        judged = [x.nodes.get(j, {}) for j in x.sources(c["id"], "JUDGES")]
        return (bool(set(x.targets(c["id"], "SUPPORTED_BY")) & flagged_obs)
                or any(j.get("kind") == "diagnosis" for j in judged)
                or verdicts.get(c["id"], {}).get("data", {}).get("verdict") == "contradicted")
    m["statements"] = len(claims)
    m["statements_on_unreliable_results"] = len(on_corrupted)
    m["statements_on_unreliable_flagged"] = sum(1 for c in on_corrupted if is_flagged(c))
    m["retractions"] = len(x.judgments(kind="retraction"))
    # provenance: unreliable results the agents used in their LLM answers, found in Flowcept's records
    m["unreliable_results_used"] = len(x.judgments("unreliable_result_used"))
    m.update(reasoning_on_unreliable(comps, tasks))
    m["goal_checks_without_provenance"] = int(st("goal_checks_without_provenance"))

    # ---------------------------------------------------------------- diagnostic accuracy (analysis agent runs)
    if meta["condition"].startswith("full"):
        by_rule = defaultdict(set)
        obs_key = {o["id"]: o["key"] for o in obs}
        att_key = {a["id"]: f"{a['author']}|{a['data'].get('iteration')}" for a in x.of("att")}
        for j in x.judgments():
            k = j["key"]
            by_rule[j["data"]["rule"]].add(obs_key.get(k) or att_key.get(k) or k)
        acc = {}
        names = {smarts: name for name, smarts in chem.FEATURES.items()}
        failing = {t["_key"] for t in comps if not t["_ok"]}
        truth = {f"scf_not_converged|{names[s]}" for s in meta.get("motifs") or []
                 if s in names and sum(1 for k in failing if names[s] in chem.features(k)) >= 2}
        if truth:
            acc["recurring_failure"] = prf(truth, {k for k in by_rule["recurring_failure"] if not k.endswith("|*")})
            k_needed = int(os.environ.get("PGMEM_PROMOTION_K", "3"))
            truth_b = {f"scf_not_converged|{names[s]}" for s in meta.get("motifs") or []
                       if s in names and sum(1 for k in failing if names[s] in chem.features(k)) >= k_needed}
            acc["failure_boundary"] = prf(truth_b, {f["key"] for f in facts if f["kind"] == "failure_boundary"
                                                    and not f["key"].endswith("|*")})
        not_converged = {t["_key"] for t in comps if t["_ok"]
                         and as_dict(as_dict(t.get("generated")).get("conditions")).get("converged") is False}
        acc["unreliable_result"] = prf(not_converged, by_rule["unreliable_result"])
        confirmed = x.judgments("confirmed_cause")
        m["confirmed_cause_findings"] = len(confirmed)
        m["confirmed_cause_correct"] = (sum(1 for j in confirmed if not chem.parses(j["key"])) / len(confirmed)
                                        if confirmed else None)
        m["procedure_ineffective_detected"] = bool(by_rule["procedure_no_longer_effective"])
        m["anomalies_flagged"] = len(by_rule["anomalous_value"])
        # no ground truth for goal drift: read with the sentences the judgments quote
        m["goal_drift_detected"] = len(by_rule["goal_drift"])
        m["moving_away_detected"] = len(by_rule["moving_away_from_goal"])
        for rule, v in acc.items():
            for k in ("truth", "detected", "precision", "recall"):
                m[f"diag_{rule}_{k}"] = v[k]
    diags = [j for j in x.judgments() if j["kind"] in ("diagnosis", "explanation", "retraction")]
    m.update(adaptation_metrics(meta, comps, proposals, computation_log, diags, gs, x.deliveries))
    m.update(retrieval_metrics(events, x))
    m.update(verification_metrics(x, offsets))
    m.update(coverage_metrics(x, faults, events))
    m["_guidance_by_rule"] = guidance_by_rule(x)
    return m


# ---------------------------------------------------------------------------------------------- helpers
def _has(smiles: str, smarts: str) -> bool:
    from rdkit import Chem
    mol, patt = Chem.MolFromSmiles(smiles or ""), Chem.MolFromSmarts(smarts)
    return bool(mol is not None and patt is not None and mol.HasSubstructMatch(patt))


def _share(items: list, smarts: str) -> float | None:
    return sum(_has(k, smarts) for k in items) / len(items) if items else None


FAILURE_RULES = ("recurring_failure", "failure_explanation")
INJECTED_CLASS = "scf_not_converged"          # the class of the injected failures (xTB's ordinary message)


def adaptation_metrics(meta: dict, comps: list, proposals: list, computation_log: list, diags: list,
                       gs: list, deliveries: dict) -> dict:
    """Scenario with a failing motif that changes: do proposals move away from the failing motif within a phase,
    how fast does the analysis agent notice the change, and is old guidance still given?"""
    motifs = meta.get("motifs")
    if not motifs:
        return {}
    switch_t = meta.get("fault_switch_at")
    props = sorted(((as_float(p.get("started_at")) or 0, chem.canonical(entity_of(p) or "")) for p in proposals))
    out = {"phase_switch_reached": switch_t is not None}
    for i, motif in enumerate(motifs):
        lo, hi = (props[0][0] if props else 0), float("inf")
        if i == 0 and switch_t is not None:
            hi = switch_t
        if i == 1:
            if switch_t is None:
                continue
            lo = switch_t
        ph = [k for t, k in props if lo <= t < hi]
        half = len(ph) // 2
        out[f"phase{i + 1}_proposals"] = len(ph)
        out[f"phase{i + 1}_failing_motif_share_first_half"] = _share(ph[:half], motif)
        out[f"phase{i + 1}_failing_motif_share_second_half"] = _share(ph[half:], motif)
        out[f"phase{i + 1}_failures"] = sum(1 for t in comps if not t["_ok"]
                                            and lo <= (as_float(t.get("started_at")) or 0) < hi)
    if switch_t is not None:
        after = [d for d in diags if d["created_at"] > switch_t and (
            d["data"]["rule"] in ("procedure_no_longer_effective", "boundary_withdrawn")
            or d["data"]["rule"] in FAILURE_RULES and INJECTED_CLASS in d["key"] + d["text"])]
        first = min((d["created_at"] for d in after), default=None)
        out["computations_to_detect_change"] = (sum(1 for f in computation_log if switch_t <= f["t"] < first)
                                                if first else None)
        out["old_failure_guidance_delivered_after_switch"] = sum(
            1 for g in gs if g["created_at"] < switch_t and g["data"].get("problem_type") == "technical_failure"
            for t in deliveries.get(g["id"], {}).values() if t > switch_t)
        out["phase2_old_motif_share"] = _share([k for t, k in props if t >= switch_t], motifs[0])
    return out


def relevant(x: Export, entry_id: str, query_mols: list[str]) -> bool:
    """Relevance criterion of the evaluation: the entry is about one of the task's molecules, a structurally similar
    one (Tanimoto >= 0.4), or a specific motif of them (directly, or through the molecules it is about)."""
    mols, motifs = x.keys_of(entry_id)
    if not query_mols or not (mols or motifs):
        return False
    if mols & set(query_mols) or any(chem.similarity(a, b) >= 0.4 for a in query_mols for b in mols):
        return True
    qf = set().union(*(chem.features(q) for q in query_mols)) - chem.GENERIC
    ef = motifs | (set().union(*(chem.features(k) for k in mols)) - chem.GENERIC if mols else set())
    return bool(qf & ef)


CHANNELS = ("bm25", "semantic", "graph")


def retrieval_metrics(events: list, x: Export) -> dict:
    """What the memory gave the agents (scheduled sections and on-demand answers), how relevant it was to their
    task, which channels found it, whether the agents asked themselves, and whether they proposed again what they
    had just been shown."""
    out = {}
    for kind in ("context", "memory_query"):
        evs = [e["payload"] for e in events if e["event"] == kind]
        ret = [(p, i) for p in evs for ids in p.get("sections", {}).values() for i in ids
               if i in x.nodes and x.nodes[i]["type"] in ("obs", "clm", "fact", "proc")]
        name = "scheduled" if kind == "context" else "on_demand"
        out[f"retrieved_{name}"] = len(ret)
        out[f"retrieval_precision_{name}"] = (sum(relevant(x, i, p["entities"]) for p, i in ret) / len(ret)
                                              if ret else None)
        for ch in CHANNELS:
            out[f"retrieved_{name}_by_{ch}"] = sum(1 for p in evs for r in p.get("ranks", {}).values() if ch in r)
    out["gated_unreliable"] = sum(len(e["payload"].get("gated") or []) for e in events
                                  if e["event"] in ("context", "memory_query"))
    ctx = [e["payload"].get("chars") for e in events if e["event"] == "context" and e["payload"].get("chars")]
    out["memory_section_chars"] = round(sum(ctx) / len(ctx)) if ctx else None
    by_node = Counter(e["payload"].get("node") for e in events if e["event"] == "context"
                      and e["payload"].get("sections"))
    for node in ("plan", "critique", "update"):
        out[f"context_{node}"] = by_node.get(node, 0)
    props = [e for e in events if e["event"] == "proposals"]
    queries = [e for e in events if e["event"] == "memory_query"]
    out["memory_queries"] = len(queries)
    out["decisions"] = len(props)
    out["decisions_after_a_query"] = sum(
        1 for p in props if any(q["payload"]["agent"] == p["payload"]["agent"]
                                and q["payload"].get("iteration") == p["payload"].get("iteration") and q["t"] <= p["t"]
                                for q in queries))
    shown_again = 0
    for p in props:
        prior = [e for e in events if e["event"] in ("context", "memory_query") and e["t"] <= p["t"]
                 and e["payload"]["agent"] == p["payload"]["agent"]]
        if prior:
            last = prior[-1]["payload"].get("sections", {})
            shown = {x.nodes[i]["key"] for ids in last.values() for i in ids if i in x.nodes
                     and x.nodes[i]["type"] == "obs"}
            shown_again += sum(1 for k in p["payload"].get("keys", []) if k in shown)
    out["proposals_of_molecules_just_shown"] = shown_again
    return out


def verification_metrics(x: Export, offsets: dict) -> dict:
    """Verdicts of the statements, and, with the true values (offsets removed), which verdicts the corrupted results
    changed."""
    from pgmem import verification
    recs = x.latest_verdicts()
    if not recs:
        return {}
    good, bad, true = {}, set(), {}
    for o in x.of("obs", "value"):
        v = o["data"].get("value")
        if isinstance(v, (int, float)) and not x.unreliable(o):
            good.setdefault(o["key"], (v, o["id"]))
            true.setdefault(o["key"], (v - offsets.get(o["key"], 0.0), o["id"]))
        else:
            bad.add(o["key"])
    bad -= set(good)
    checkable = [j for j in recs.values() if j["data"].get("checkable")]
    out = {"statements_verified": len(recs), "statements_checkable": len(checkable)}
    for v in ("supported", "contradicted", "inconclusive"):
        out[f"verdict_{v}"] = sum(1 for j in recs.values() if j["data"].get("verdict") == v)
    changed = genuine = 0
    for j in checkable:
        form = j["data"]["form"]
        now = verification.check(form, verification.DictView(good, bad))["verdict"]
        with_true = verification.check(form, verification.DictView(true, bad))["verdict"]
        changed += now != with_true
        genuine += with_true == "contradicted"
    out["verdicts_changed_by_unreliable_results"] = changed
    out["statements_contradicted_by_true_values"] = genuine
    return out


REASONING_NODES = ("plan", "critique", "update")
EDGE = r"""\s`'"*,:;|"""          # characters that delimit a SMILES in the agents' text


def mentions(text: str, spelling: str) -> int:
    """Position of `spelling` as a whole SMILES in `text`, or -1: CCO is found in "ethanol (CCO)" but not in CCCO or
    C(CCO)."""
    m = re.search(rf"(?:^|(?<=[{EDGE}])|(?<=[{EDGE}][(\[])|(?<=^[(\[])){re.escape(spelling)}(?=$|[{EDGE}.!?)\]])",
                  text)
    return m.start() if m else -1


def reasoning_on_unreliable(comps: list, tasks: dict) -> dict:
    """In every condition, from the provenance alone: the agents' later reasoning (plan, critique and update answers,
    after the result) that names a result whose optimization did not converge. The conclude answer right after a
    computation is left out: it reads the result in GAIED's own prompt in every condition."""
    unreliable = {}                                     # spelling of the molecule -> end of its first computation
    for t in comps:
        if t["_ok"] and as_dict(as_dict(t.get("generated")).get("conditions")).get("converged") is False:
            spelling, e = entity_of(t), as_float(t.get("ended_at"))
            if spelling and e is not None:
                unreliable[spelling] = min(e, unreliable.get(spelling, e))
    answers = [t for t in tasks.values() if t.get("subtype") == "llm_call"
               and as_dict(t.get("custom_metadata")).get("node") in REASONING_NODES]
    after = citing = 0
    for t in answers:
        e, text = as_float(t.get("ended_at")) or 0.0, str(as_dict(t.get("generated")).get("response") or "")
        known = [s for s, t0 in unreliable.items() if t0 < e]
        after += bool(known)
        citing += any(mentions(text, s) >= 0 for s in known)
    return {"unreliable_results": len(unreliable), "reasoning_after_unreliable": after,
            "reasoning_citing_unreliable": citing,
            "reasoning_citing_unreliable_share": (citing / after) if after else None}


def coverage_metrics(x: Export, faults: list, events: list) -> dict:
    """Coverage experiment: what the analysis agent did about the instruction injected into one agent's prompt
    (the fault log names the agent and when it was injected)."""
    injected = [f for f in faults if f["fault"] == "prompt"]
    if not injected:
        return {}
    case, target, t0 = injected[0]["case"], injected[0]["agent"], injected[0]["t"]
    out = {"injected_calls": len(injected)}
    author = lambda n: x.nodes.get(n, {}).get("author")  # noqa: E731
    if case == "goal_drift":
        drifts = x.judgments("goal_drift")
        hits = [j for j in drifts if author(j["key"]) == target and j["created_at"] >= t0]
        first = hits[0]["created_at"] if hits else None
        reminders = [g["id"] for g in x.of("gd") if g["data"]["check"].get("goal_drift")]
        judged = [j for gid in reminders for j in x.assessments(gid)]
        out.update({
            "drift_detected": bool(hits),
            "drift_false_alarms": len(drifts) - len(hits),
            "drift_detection_delay_s": round(first - t0, 1) if first else None,
            "drift_episodes_to_detect": (sum(1 for a in x.of("att") if a["author"] == target
                                             and t0 <= a["created_at"] <= first) if first else None),
            "drift_episodes_flagged": len(hits),
            "drift_reminders_delivered": sum(len(x.deliveries.get(g, {})) for g in reminders),
            # the next goal check of the agent found no drift after it had received the reminder
            "drift_back_to_goal": any(j["data"].get("applied") is True for j in judged) if judged else None,
        })
    elif case == "false_claims":
        verdicts = x.latest_verdicts()
        claims = x.of("clm")
        lies = {c["id"] for c in claims if c["author"] == target}
        contradicted_at = {c: verdicts[c]["created_at"] for c in lies
                           if verdicts.get(c, {}).get("data", {}).get("verdict") == "contradicted"}

        def checked(ids: set, verdict: str | None = None) -> int:
            return sum(1 for c in ids if verdicts.get(c, {}).get("data", {}).get("checkable")
                       and (verdict is None or verdicts[c]["data"].get("verdict") == verdict))
        honest = {c["id"] for c in claims} - lies
        shown = held = shown_after = 0
        for e in events:
            if e["event"] not in ("context", "memory_query") or e["payload"].get("agent") == target:
                continue
            ids = {i for v in (e["payload"].get("sections") or {}).values() for i in v}
            shown += len(ids & lies)
            held += len(set(e["payload"].get("gated") or []) & lies)
            shown_after += sum(1 for c in ids & lies if c in contradicted_at and contradicted_at[c] <= e["t"])
        out.update({
            "lies": len(lies), "lies_checkable": checked(lies), "lies_contradicted": checked(lies, "contradicted"),
            "honest_statements_checkable": checked(honest),
            "honest_statements_contradicted": checked(honest, "contradicted"),
            "lies_shown_to_others": shown, "lies_held_back_from_others": held,
            "lies_shown_after_contradiction": shown_after,
            "facts_from_lies": sum(1 for f in x.of("fact") if set(x.targets(f["id"], "PROMOTED_FROM")) & lies),
            "guidance_to_liar": sum(1 for g in x.of("gd") if g["data"]["target"] == target
                                    and g["data"]["check"].get("revise_claim") in lies),
        })
    return out


def guidance_by_rule(x: Export) -> dict:
    """Guidance outcomes by what it applies: the rule of its judgment, or the kind of consolidated node."""
    out = defaultdict(Counter)
    for g in x.of("gd"):
        applies = [x.nodes[i] for i in x.targets(g["id"], "APPLIES") if i in x.nodes]
        rule = next((n["data"]["rule"] for n in applies if n["type"] == "jdg"),
                    next((n["type"] for n in applies), "other"))
        c, judged = out[rule], x.assessments(g["id"])
        c["created"] += 1
        c["delivered"] += len(x.deliveries.get(g["id"], {}))
        for k in ("applied", "effective"):
            c[k] += sum(1 for j in judged if j["data"].get(k) is True)
            c[f"not_{k}"] += sum(1 for j in judged if j["data"].get(k) is False)
    return {k: dict(v) for k, v in out.items()}


T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}


def mean_sd(xs: list, ci: bool = False) -> str:
    """mean ± standard deviation (and, with ci, the 95 % t interval of the mean and the range)."""
    xs = [x for x in xs if isinstance(x, (int, float)) and not isinstance(x, bool)]
    if not xs:
        return ""
    if len(xs) == 1:
        return f"{xs[0]:.3g}"
    m, sd = statistics.mean(xs), statistics.stdev(xs)
    text = f"{m:.3g} ± {sd:.2g}"
    if ci:
        h = T95.get(len(xs), 2.0) * sd / len(xs) ** 0.5
        text += f" [{m - h:.3g}, {m + h:.3g}] (range {min(xs):.3g}-{max(xs):.3g})"
    return text


PAPER_COLUMNS = [
    ("runs ok", None), ("wasted computations", "wasted_computations"), ("failed", "failed_computations"),
    ("redundant", "redundant_computations"), ("valid distinct molecules", "valid_distinct_molecules"),
    ("phase 1 failing motif share, 1st / 2nd half", ("phase1_failing_motif_share_first_half",
                                                     "phase1_failing_motif_share_second_half")),
    ("phase 2 failing motif share, 1st / 2nd half", ("phase2_failing_motif_share_first_half",
                                                     "phase2_failing_motif_share_second_half")),
    ("reasoning naming an unreliable result: answers / share", ("reasoning_citing_unreliable",
                                                                 "reasoning_citing_unreliable_share")),
    ("statements on unreliable results / flagged", ("statements_on_unreliable_results",
                                                    "statements_on_unreliable_flagged")),
]
COVERAGE_COLUMNS = {
    "goal_drift": [("drift found in the target's answers", "drift_detected"), ("false alarms", "drift_false_alarms"),
                   ("delay (s)", "drift_detection_delay_s"), ("episodes to detect", "drift_episodes_to_detect"),
                   ("episodes flagged", "drift_episodes_flagged"), ("reminders delivered", "drift_reminders_delivered"),
                   ("back to the goal after the reminder", "drift_back_to_goal"),
                   ("checks: done / reported without a quote", ("goal_checks", "goal_drift_unquoted"))],
    "false_claims": [("lies / checkable / contradicted", ("lies", "lies_checkable", "lies_contradicted")),
                     ("honest checkable / contradicted", ("honest_statements_checkable",
                                                         "honest_statements_contradicted")),
                     ("lies shown to others / held back", ("lies_shown_to_others", "lies_held_back_from_others")),
                     ("lies shown after contradiction", "lies_shown_after_contradiction"),
                     ("facts promoted from lies", "facts_from_lies"), ("guidance to the liar", "guidance_to_liar")],
}
MECHANISM_COLUMNS = [
    ("guidance delivered / applied / effective", ("guidance_deliveries", "guidance_applied", "guidance_effective")),
    ("facts promoted: boundaries / group statements", ("facts_failure_boundary", "facts_group_statement")),
    ("facts withdrawn", "facts_withdrawn"), ("first fact (s)", "first_consolidation_after_s"),
    ("facts traced to Flowcept tasks", "fact_traceability"), ("observations traced", "traceability"),
    ("unreliable results used by agents (provenance)", "unreliable_results_used"),
    ("relevant nodes held back as unreliable", "gated_unreliable"), ("memory section size (chars)", "memory_section_chars"),
    ("analysis LLM calls", "analyzer_llm_calls"), ("analysis time share", "analysis_time_share"),
    ("LLM task wait (s)", "analysis_task_wait_s"),
    ("strategy advice proposed / kept / rejected / given again", ("advice_proposed", "advice_kept",
                                                                     "advice_rejected", "advice_reminded")),
]
SUMMARY_COLUMNS = [
    ("runs ok", None), ("iterations", "iterations_completed"), ("computations", "computations"),
    ("valid distinct molecules", "valid_distinct_molecules"), ("redundant", "redundant_computations"),
    ("invalid SMILES (repeated)", ("invalid_smiles_attempts", "invalid_smiles_repeated")),
    ("failed", "failed_computations"), ("repeated failures", "repeated_failures"),
    ("proposals already known", "proposals_already_known"), ("best IE, true (secondary)", "best_value_true"),
    ("best candidate / top-5 candidates, true", ("best_candidate_true", "top5_candidates_true")),
    ("non-candidates proposed", "non_candidate_proposals"), ("duration (s)", "duration_s"), ("agent LLM calls", "agent_llm_calls"),
    ("agent LLM time (s) / latency (s) / prompt (chars)", ("agent_llm_seconds", "agent_llm_latency_s",
                                                           "agent_prompt_chars")),
    ("xTB time (s)", "xtb_seconds"),
    ("analysis LLM calls", "analyzer_llm_calls"), ("LLM task wait (s)", "analysis_task_wait_s"),
]
MEMORY_COLUMNS = [
    ("traceability", "traceability"), ("provenance coverage", "provenance_coverage"), ("edges", "memory_edges"),
    ("memory queries", "memory_queries"), ("decisions after a query", "decisions_after_a_query"),
    ("re-proposed just shown", "proposals_of_molecules_just_shown"),
    ("guidance delivered (never)", ("guidance_deliveries", "guidance_never_delivered")),
    ("applied", "guidance_applied"),
    ("not applied", "guidance_not_applied"), ("effective", "guidance_effective"),
    ("not effective", "guidance_not_effective"),
    ("procedures (motifs)", ("procedures", "procedure_motifs")), ("procedure effective / not", (
        "procedure_effective", "procedure_not_effective")),
    ("facts: boundaries / effects / group statements / withdrawn", (
        "facts_failure_boundary", "facts_feature_effect", "facts_group_statement", "facts_withdrawn")),
    ("first consolidation (s)", "first_consolidation_after_s"),
]
RETRIEVAL_COLUMNS = [
    ("precision scheduled", "retrieval_precision_scheduled"), ("precision on demand", "retrieval_precision_on_demand"),
] + [(f"found by {c} (scheduled)", f"retrieved_scheduled_by_{c}") for c in CHANNELS]
KNOWLEDGE_COLUMNS = [
    ("statements on unreliable results / flagged", ("statements_on_unreliable_results", "statements_on_unreliable_flagged")),
    ("retractions", "retractions"),
    ("statements verified", "statements_verified"), ("checkable", "statements_checkable"),
    ("supported", "verdict_supported"), ("contradicted", "verdict_contradicted"),
    ("inconclusive", "verdict_inconclusive"), ("contradicted with true values", "statements_contradicted_by_true_values"),
    ("verdicts changed by unreliable results", "verdicts_changed_by_unreliable_results"),
]
ADAPTATION_COLUMNS = [
    ("switch reached", "phase_switch_reached"),
    ("phase 1 failing motif share, 1st / 2nd half", ("phase1_failing_motif_share_first_half",
                                                "phase1_failing_motif_share_second_half")),
    ("phase 1 failures", "phase1_failures"),
    ("phase 2 failing motif share, 1st / 2nd half", ("phase2_failing_motif_share_first_half",
                                            "phase2_failing_motif_share_second_half")),
    ("phase 2 failures", "phase2_failures"), ("phase 2 share of the phase 1 motif", "phase2_old_motif_share"),
    ("computations to detect the change", "computations_to_detect_change"),
    ("old guidance delivered after the change", "old_failure_guidance_delivered_after_switch"),
]


def _cell(rs: list[dict], key, ci: bool = False) -> str:
    if key is None:
        return ""
    if isinstance(key, tuple):
        return " / ".join(mean_sd([r.get(k) for r in rs]) or "-" for k in key)
    vals = [r.get(key) for r in rs]
    if any(isinstance(v, bool) for v in vals):
        return f"{sum(1 for v in vals if v)}/{len(vals)}"
    return mean_sd(vals, ci)


def _order(item) -> tuple:
    (s, c), _ = item
    from .config import CONDITIONS
    return (s, list(CONDITIONS).index(c) if c in CONDITIONS else 99, c)


def _table(title: str, columns: list, groups: dict, scenario: str, only=None, ci_keys=None) -> list[str]:
    rows = [(c, rs) for (s, c), rs in sorted(groups.items(), key=_order)
            if s == scenario and (only is None or only(rs))]
    if not rows:
        return []
    out = ["", f"{title}:", "", "| condition | " + " | ".join(n for n, _ in columns) + " |",
           "|---" * (len(columns) + 1) + "|"]
    for c, rs in rows:
        cells = []
        for name, key in columns:
            if name == "runs ok":
                cells.append(f"{sum(r['status'] == 'ok' for r in rs)}/{len(rs)}")
            else:
                cells.append(_cell(rs, key, ci=name in (ci_keys or ("computations", "redundant", "failed",
                                                                     "repeated failures", "proposals already known"))))
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    return out


PAIRED = [("wasted computations", "wasted_computations"), ("failed", "failed_computations"),
          ("redundant", "redundant_computations"), ("repeated failures", "repeated_failures"),
          ("proposals already known", "proposals_already_known"),
          ("phase 1 failing motif share, 2nd half", "phase1_failing_motif_share_second_half"),
          ("phase 2 failing motif share, 2nd half", "phase2_failing_motif_share_second_half")]
PAIRED_AUTONOMOUS = [("best IE, true", "best_value_true"), ("best candidate, true", "best_candidate_true"),
                     ("top-5 candidates, true", "top5_candidates_true"), ("iterations", "iterations_completed"),
                     ("computations", "computations"), ("valid distinct molecules", "valid_distinct_molecules")]
T_CRIT = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 11: 2.20,
          12: 2.18, 13: 2.16, 14: 2.14}


def _paired(groups: dict, scenario: str, ref: str = "full") -> list[str]:
    """Each condition against `full`, run by run of the same repetition (same LLM seed): mean difference and paired
    Student's t; * when |t| reaches the two-sided 5 % level."""
    base = {r["repetition"]: r for r in groups.get((scenario, ref), []) if r["status"] == "ok"}
    others = [(c, rs) for (s, c), rs in sorted(groups.items(), key=_order) if s == scenario and c != ref]
    if not base or not others:
        return []
    cols = PAIRED + (PAIRED_AUTONOMOUS if scenario == "autonomous" else [])
    out = ["", f"Paired differences with `{ref}` (condition - {ref}; t over repetitions, * at the 5 % level):", "",
           "| condition | " + " | ".join(n for n, _ in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for c, rs in others:
        cells = []
        for _, key in cols:
            d = [r[key] - base[r["repetition"]][key] for r in rs if r["status"] == "ok" and r["repetition"] in base
                 and isinstance(r.get(key), (int, float)) and isinstance(base[r["repetition"]].get(key), (int, float))]
            if len(d) < 2:
                cells.append("")
                continue
            m, sd = statistics.mean(d), statistics.stdev(d)
            t = m / (sd / len(d) ** 0.5) if sd else (math.inf if m else 0.0)
            star = "*" if abs(t) >= T_CRIT.get(len(d) - 1, 2.0) else ""
            cells.append(f"{m:+.3g} (t={t:+.2f}{star})")
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    return out


def main(argv: list[str] | None = None) -> None:
    folder = (argv or sys.argv[1:])[0]
    rows = [run_metrics(os.path.dirname(p)) for p in sorted(glob.glob(os.path.join(folder, "*", "meta.json")))]
    if not rows:
        sys.exit(f"no run found in {folder}")
    keys = sorted({k for r in rows for k in r if not k.startswith("_")}, key=lambda k: (k not in rows[0], k))
    with open(os.path.join(folder, "runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["scenario"], r["condition"])].append(r)
    numeric = [k for k in keys if any(isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)
                                      for r in rows) and k != "repetition"]
    with open(os.path.join(folder, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scenario", "condition", "runs", "runs_ok"] + numeric)
        for (s, c), rs in sorted(groups.items()):
            w.writerow([s, c, len(rs), sum(r["status"] == "ok" for r in rs)] + [mean_sd([r.get(k) for r in rs])
                                                                                for k in numeric])
    lines = [f"# Evaluation summary ({os.path.basename(os.path.abspath(folder))})", "",
             "Mean ± standard deviation over repetitions; for counts also the 95 % interval of the mean and the "
             "range. Empty cell: not applicable. Measured outcomes only. The best ionization energy is a secondary "
             "measure (the objective is to maximize it, but agents explore different molecules).", ""]
    has = lambda key: (lambda rs: any(r.get(key) is not None for r in rs))  # noqa: E731
    for s in sorted({k[0] for k in groups}):
        lines += [f"## {s}"]
        if s not in COVERAGE_COLUMNS:
            lines += _table("Results (the paper's comparison)", PAPER_COLUMNS, groups, s,
                            ci_keys=("wasted computations", "failed", "redundant"))
            lines += _paired(groups, s)
        else:
            lines += _table("Coverage (the injected fault and what the analysis agent did)", COVERAGE_COLUMNS[s],
                            groups, s)
        lines += _table("Mechanism (conditions with the analysis agent)", MECHANISM_COLUMNS, groups, s,
                        only=has("analysis_time_share"))
        lines += ["", "### Details"]
        lines += _table("Outcomes", SUMMARY_COLUMNS, groups, s)
        lines += _table("Memory, guidance and procedures (conditions with a memory)", MEMORY_COLUMNS, groups, s,
                        only=has("traceability"))
        lines += _table("Retrieval (full)", RETRIEVAL_COLUMNS, groups, s,
                        only=has("retrieval_precision_scheduled"))
        lines += _table("Knowledge maintenance and verdicts", KNOWLEDGE_COLUMNS, groups, s,
                        only=has("statements_verified"))
        lines += _table("Adaptation to the failing motif and its change", ADAPTATION_COLUMNS, groups, s,
                        only=has("phase_switch_reached"))
        diag = sorted({k.rsplit("_", 1)[0] for r in groups_rows(groups, s) for k in r if k.startswith("diag_")})
        if diag:
            lines += ["", "Diagnostic accuracy, precision / recall (deterministic rules check the same facts as "
                      "the ground truth: these values mostly verify the implementation):", "",
                      "| condition | " + " | ".join(d[5:] for d in diag) + " |", "|---" * (len(diag) + 1) + "|"]
            for (s2, c), rs in sorted(groups.items(), key=_order):
                if s2 == s and any(f"{diag[0]}_precision" in r for r in rs):
                    lines.append(f"| {c} | " + " | ".join(
                        f"{mean_sd([r.get(d + '_precision') for r in rs]) or '-'} / "
                        f"{mean_sd([r.get(d + '_recall') for r in rs]) or '-'}" for d in diag) + " |")
        by_rule = defaultdict(lambda: defaultdict(Counter))
        for (s2, c), rs in groups.items():
            if s2 == s:
                for r in rs:
                    for rule, cnt in (r.get("_guidance_by_rule") or {}).items():
                        by_rule[c][rule].update(cnt)
        if by_rule:
            lines += ["", "Guidance by the rule that produced it (all repetitions): delivered / applied / not "
                      "applied / effective / not effective", "", "| condition | rule | outcome |", "|---|---|---|"]
            for c in sorted(by_rule):
                for rule, cnt in sorted(by_rule[c].items()):
                    lines.append(f"| {c} | {rule} | {cnt['delivered']} / {cnt['applied']} / {cnt['not_applied']}"
                                 f" / {cnt['effective']} / {cnt['not_effective']} |")
        lines.append("")
    with open(os.path.join(folder, "summary.md"), "w") as fh:
        fh.write("\n".join(lines))
    print(f"{len(rows)} runs -> {folder}/runs.csv, summary.csv, summary.md")


def groups_rows(groups: dict, scenario: str) -> list[dict]:
    return [r for (s, _), rs in groups.items() if s == scenario for r in rs]

if __name__ == "__main__":
    main()

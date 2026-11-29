"""
Tests of what the analysis agent added: severity and action of every finding, the policy table, the scientific range
check, the pre-flight check, the provenance hierarchy, the behaviour detectors (stalled loops, retry storms, slow
tasks), the correlation of provenance and memory, and the richer post-execution report.
Scripted LLM, no xTB. Needs a Redis server: REDIS_HOST / REDIS_PORT. Run: python tests/test_analyzer_extra.py
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]

import test_pgmem as base  # noqa: E402  (its helpers: setup, client, drain, fail, diagnoses; sets the scripted LLM)
from pgmem import policy, preflight, verification  # noqa: E402
from pgmem.analyzer import Analyzer, write_report  # noqa: E402
from pgmem.provenance import JsonlProvenance, ProvenanceIndex  # noqa: E402
from pgmem.retrieval import unreliable  # noqa: E402
from pgmem.schema import Guidance  # noqa: E402

OK, drain, diagnoses = base.OK, base.drain, base.diagnoses
BAD = {**base.COND, "converged": False, "opt_steps": 250}


@contextlib.contextmanager
def env(**kv):
    """Set environment variables for the duration of a test (None removes one)."""
    old = {k: os.environ.get(k) for k in kv}
    try:
        for k, v in kv.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def source_setup(**kw):
    src = base.FakeSource()
    cfg, s, an = base.setup(source=src, **kw)
    return cfg, s, an, src


def feed(src, *recs):
    """Provenance records as the analysis agent receives them."""
    for r in recs:
        src.index.add(r)
        src.pending.append(r)


def node(tid, name, t, wf="w1", parent="run1"):
    return {"task_id": tid, "subtype": "langgraph_node", "activity_id": name, "workflow_id": wf, "campaign_id": "c1",
            "started_at": str(1000.0 + t), "ended_at": str(1000.5 + t), "status": "FINISHED", "parent_task_id": parent}


def llm(tid, with_calls, wf="w1", has_tools=True):
    return {"task_id": tid, "subtype": "llm_call", "activity_id": "model", "workflow_id": wf, "campaign_id": "c1",
            "status": "FINISHED", "used": {"has_tools": has_tools},
            "generated": {"tool_calls": [{"name": "x"}]} if with_calls else {"response": "text"}}


def compute(tid, seconds, t=0.0, wf="w1", parent=None, sub="tool_call"):
    rec = {"task_id": tid, "subtype": sub, "activity_id": "compute_ionization_energy", "workflow_id": wf,
           "campaign_id": "c1", "started_at": str(1000.0 + t), "ended_at": str(1000.0 + t + seconds),
           "status": "FINISHED", "used": {"input": "{'smiles': 'CCO'}"}}
    if parent:
        rec["parent_task_id"] = parent
    return rec


# --------------------------------------------------------------------------------------------- policy
def test_every_rule_the_analyzer_emits_has_a_policy_and_the_table_is_valid():
    src = open(os.path.join(ROOT, "pgmem", "analyzer.py"), encoding="utf-8").read()
    rules = set(re.findall(r'_diagnose\(\s*"(\w+)"', src)) | set(re.findall(r'_report_contradiction\([^"]*"(\w+)"', src))
    rules |= set(re.findall(r'_data_quality\([^)]*"(\w+)"\)', src)) | {"invalid_artifact", "procedure_guidance"}
    missing = {r for r in rules if r not in policy.RULE_POLICY}
    assert not missing, missing
    assert len(rules) >= 20, rules                           # the scan really found the rules
    for rule, (sev, act) in policy.RULE_POLICY.items():
        assert sev in policy.SEVERITIES and act in policy.ACTIONS, (rule, sev, act)


def test_severity_escalates_by_one_level_and_stops_at_high():
    assert [policy.escalate(s) for s in policy.SEVERITIES] == ["medium", "high", "high"]
    assert policy.stamp("redundant_computation") == ("low", "block")
    assert policy.stamp("redundant_computation", escalated=True) == ("medium", "block")
    assert policy.worst(["low", "high", "medium"]) == "high" and policy.worst([]) == "low"


def test_findings_and_guidance_carry_severity_and_action():
    cfg, s, an = base.setup()
    c = base.client(s, cfg, "a1")
    base.fail(c, "CCO")
    base.fail(c, "CCO")
    drain(an)
    d = diagnoses(s, "repeated_failure")[0]
    assert (d.data["context"]["severity"], d.data["context"]["action"]) == ("medium", "block")
    g = [x for x in s.all_guidance() if x.check.get("avoid_keys") == ["CCO"]][0]
    assert (g.check["severity"], g.check["action"]) == ("medium", "block")
    assert g.check["avoid_keys"] == ["CCO"]                  # the machine-checkable part is untouched
    c.record_result("CC#N", 12.0, BAD, "t1", "w1", "c1")
    drain(an)
    inv = diagnoses(s, "invalid_artifact")[0]
    assert (inv.data["context"]["severity"], inv.data["context"]["action"]) == ("high", "block")
    assert inv.data["context"]["subject"] and inv.data["problem_type"] == "data_quality"   # the old fields stay


def test_a_finding_with_dependents_is_escalated():
    cfg, s, an = base.setup()
    an._diagnose("redundant_computation", "K1", "t", "workflow", "observation", [])
    an._diagnose("redundant_computation", "K2", "t", "workflow", "observation", [],
                 context={"affected": [{"node": "m3:abc", "depth": 1, "via": ["SUPPORTED_BY"]}]})
    by = {d.key: d.data["context"]["severity"] for d in diagnoses(s, "redundant_computation")}
    assert by == {"K1": "low", "K2": "medium"}


def test_defaults_keep_the_earlier_behaviour():
    with env(PGMEM_PREFLIGHT=None, PGMEM_VALUE_BOUNDS=None):
        assert policy.preflight_mode() == "off" and policy.value_bounds() is None
        assert policy.range_issues(1e9) == []
    with env(PGMEM_PREFLIGHT="nonsense"):
        assert policy.preflight_mode() == "off"


# --------------------------------------------------------------------------------------------- range check
def test_a_value_outside_the_physical_bounds_makes_the_result_unreliable():
    with env(PGMEM_VALUE_BOUNDS="0,25"):
        cfg, s, an = base.setup()
        c = base.client(s, cfg, "a1")
        c.record_result("CC#N", 14.0, OK, "t1", "w1", "c1")
        c.record_result("CCO", 40.0, OK, "t2", "w1", "c1")
        c.record_result("CCCO", -3.0, OK, "t3", "w1", "c1")
        drain(an)
    found = {d.data["context"]["subject"]: d for d in diagnoses(s, "out_of_range_value")}
    assert len(found) == 2 and not diagnoses(s, "invalid_artifact")
    d = next(iter(found.values()))
    assert (d.data["context"]["severity"], d.data["context"]["action"]) == ("high", "block")
    ok, high = s.by_key("M1", "CC#N")[0], s.by_key("M1", "CCO")[0]
    assert unreliable(s, ok) is None and "outside the physical bounds" in unreliable(s, high)
    good, bad = verification.results(s)                       # the memory side excludes it by the existing mechanism
    assert set(good) == {"CC#N"} and bad == {"CCO", "CCCO"}


def test_no_bounds_no_range_check():
    with env(PGMEM_VALUE_BOUNDS=None):
        cfg, s, an = base.setup()
        base.client(s, cfg, "a1").record_result("CCO", 40.0, OK, "t1", "w1", "c1")
        drain(an)
    assert not diagnoses(s, "out_of_range_value")


# --------------------------------------------------------------------------------------------- pre-flight
def _preflight_events(s):
    return [json.loads(f["payload"]) for _, f in s.r.xrange(s._k("events")) if f["event"] == "preflight"]


def test_preflight_is_off_by_default_and_reads_nothing():
    with env(PGMEM_PREFLIGHT=None):
        cfg, s, an = base.setup()
        d = preflight.preflight(s, "C1CC(", "a1")
    assert d.action == "allow" and d.rule == "off" and not _preflight_events(s)


def test_preflight_modes_warn_and_block():
    cfg, s, an = base.setup()
    c = base.client(s, cfg, "a1")
    base.fail(c, "CCO")
    base.fail(c, "CCO")
    with env(PGMEM_PREFLIGHT="warn"):
        w = preflight.preflight(s, "CCO", "a2")
    assert w.action == "allow" and w.would_block and w.rule == "repeated_failure" and len(w.guidance_ids) == 2
    with env(PGMEM_PREFLIGHT="block"):
        b = preflight.preflight(s, "OCC", "a2")               # another spelling of the same molecule
    assert b.action == "block" and b.would_block and b.rule == "repeated_failure"
    assert [e.kind for e in s.all("M2")].count("failure") == 2     # a blocked entity writes nothing to the memory
    drain(an)
    stats = s.r.hgetall(an.stats_key)
    assert stats["preflight_blocked"] == "1" and stats["preflight_warned"] == "1"


def test_preflight_blocks_what_is_certain_and_only_warns_for_a_feature():
    cfg, s, an = base.setup()
    s.add_guidance(Guidance("avoid CCCC", "workflow", "observation", "*",
                            {"avoid_keys": ["CCCC"], "action": "block"}))
    s.add_guidance(Guidance("nitriles fail", "technical_failure", "observation", "*",
                            {"failure_class": "scf", "feature": "nitrile", "avoid_keys": [], "action": "block"}))
    s.add_guidance(Guidance("only for a2", "workflow", "observation", "a2",
                            {"avoid_keys": ["CCCCC"], "action": "block"}))
    with env(PGMEM_PREFLIGHT="block"):
        invalid = preflight.preflight(s, "C1CC(", "a1")
        avoid = preflight.preflight(s, "CCCC", "a1")
        feat = preflight.preflight(s, "CC#N", "a1")
        other = preflight.preflight(s, "CCCCC", "a1")
        mine = preflight.preflight(s, "CCCCC", "a2")
    assert invalid.action == "block" and invalid.rule == "invalid_entity"
    assert avoid.action == "block" and avoid.rule == "guidance_avoid" and len(avoid.guidance_ids) == 1
    assert feat.action == "allow" and not feat.would_block and feat.warnings and "nitrile" in feat.warnings[0]
    assert other.action == "allow" and mine.action == "block"     # guidance for another agent does not apply


def test_preflight_leaves_the_reuse_of_results_to_claim_or_wait():
    cfg, s, an = base.setup()
    c = base.client(s, cfg, "a1")
    c.record_result("CCO", 10.0, OK, "t1", "w1", "c1")
    value, claim = asyncio.run(base.client(s, cfg, "a2").claim_or_wait("OCC", OK))
    assert value == 10.0 and claim is None                    # the caller stops here: no pre-flight check
    s.add_guidance(Guidance("avoid CCO", "workflow", "observation", "*", {"avoid_keys": ["CCO"], "action": "block"}))
    with env(PGMEM_PREFLIGHT="block"):
        d = preflight.preflight(s, "OCC", "a2")               # asked anyway, it judges only whether to compute
    assert d.action == "block" and d.rule == "guidance_avoid"


def test_preflight_feature_warning_needs_a_failure_class():
    cfg, s, an = base.setup()
    s.add_guidance(Guidance("about nitriles", "workflow", "observation", "*", {"feature": "nitrile"}))
    with env(PGMEM_PREFLIGHT="block"):
        d = preflight.preflight(s, "CC#N", "a1")
    assert d.action == "allow" and not d.warnings and not d.guidance_ids


# --------------------------------------------------------------------------------------------- hierarchy
def test_tree_path_and_sequence_on_a_synthetic_run():
    idx = ProvenanceIndex()
    for r in (node("n1", "plan", 0), node("n2", "tool_calling", 1), node("n3", "simulate", 2),
              compute("c1", 3, 2.1, parent="n3"), compute("c2", 3, 2.2, parent="n3"), llm("l1", True)):
        idx.add(r)
    assert idx.sequence("w1") == ["plan", "tool_calling", "simulate"]
    assert [x["activity_id"] for x in idx.path("c1")] == ["simulate", "compute_ionization_energy"]
    (root,) = idx.tree()
    assert root["subtype"] == "campaign" and root["task_id"] == "c1"
    (wf,) = root["children"]
    run = next(c for c in wf["children"] if c["subtype"] == "graph_run")
    assert wf["subtype"] == "workflow" and run["task_id"] == "run1"
    assert [c["activity_id"] for c in run["children"]] == ["plan", "tool_calling", "simulate"]
    assert {c["task_id"] for c in run["children"][2]["children"]} == {"c1", "c2"}
    assert any(c["subtype"] == "llm_call" for c in wf["children"])
    assert idx.tree("another-campaign") == []


def test_a_cyclic_parent_chain_does_not_hang():
    idx = ProvenanceIndex()
    idx.add({"task_id": "a", "parent_task_id": "b", "subtype": "tool_call", "workflow_id": "w"})
    idx.add({"task_id": "b", "parent_task_id": "a", "subtype": "tool_call", "workflow_id": "w"})
    assert len(idx.path("a")) == 2 and idx.tree() is not None


def test_tree_on_a_real_gaied_file():
    path = os.path.join(ROOT, "output", "flowcept_buffer.jsonl")
    src = JsonlProvenance(path)
    assert src.poll()
    first = next(w for root in src.index.tree() for w in root["children"]
                 if any(c["subtype"] == "graph_run" for c in w["children"]))
    run = next(c for c in first["children"] if c["subtype"] == "graph_run")
    names = [c["activity_id"] for c in run["children"]]
    assert names[:4] == ["plan", "tool_calling", "simulate", "conclude"], names
    simulate = next(c for c in run["children"] if c["activity_id"] == "simulate")
    assert simulate["children"] and all(c["subtype"] == "tool_call" for c in simulate["children"])


# --------------------------------------------------------------------------------------------- behaviour
def test_a_stalled_node_cycle_is_a_loop_but_normal_iterations_are_not():
    cfg, s, an, src = source_setup()
    t = 0
    for i in range(4):                                        # four normal iterations
        for name in ("plan", "tool_calling", "simulate", "conclude"):
            feed(src, node(f"ok-{t}", name, t, wf="w-ok"))
            t += 1
    for i in range(4):                                        # a short cycle that computes is progress, no loop
        for name in ("plan", "simulate"):
            feed(src, node(f"pg-{t}", name, t, wf="w-prog"))
            t += 1
    for i in range(3):                                        # the graph turns without computing
        for name in ("plan", "tool_calling"):
            feed(src, node(f"lp-{t}", name, t, wf="w-loop"))
            t += 1
    drain(an)
    loops = diagnoses(s, "loop_detected")
    assert len(loops) == 1 and "plan -> tool_calling repeated at least 3 times" in loops[0].text, [d.text for d in loops]
    assert loops[0].data["context"]["action"] == "stop" and len(loops[0].prov_refs) == 6


def test_the_loop_length_setting_is_respected():
    with env(PGMEM_LOOP_N="5"):
        cfg, s, an, src = source_setup()
        for i in range(8):
            feed(src, node(f"p{i}", "plan" if i % 2 == 0 else "tool_calling", i))
        drain(an)
        assert not diagnoses(s, "loop_detected")
    with env(PGMEM_LOOP_N="4"):
        cfg, s, an, src = source_setup()
        for i in range(8):
            feed(src, node(f"p{i}", "plan" if i % 2 == 0 else "tool_calling", i))
        drain(an)
        assert len(diagnoses(s, "loop_detected")) == 1


def test_a_series_of_llm_calls_without_tool_calls_is_a_retry_storm():
    with env(PGMEM_STORM_N=None, TOOL_CALL_RETRIES="3"):      # the first call and 3 retries: 4 in a row
        assert policy.storm_n() == 4
        cfg, s, an, src = source_setup()
        feed(src, llm("a1", False), llm("a2", False), llm("a3", True), llm("a4", False), llm("a5", False),
             llm("a6", False))                                           # a success resets
        drain(an)
        assert not diagnoses(s, "retry_storm")
        feed(src, llm("a7", False))
        drain(an)
        storm = diagnoses(s, "retry_storm")
        assert len(storm) == 1 and storm[0].data["context"]["action"] == "stop" and len(storm[0].prov_refs) == 4
        feed(src, llm("a8", False))                           # the same series is not diagnosed twice
        drain(an)
        assert len(diagnoses(s, "retry_storm")) == 1
        assert diagnoses(s, "llm_without_tool_calls")         # the per-call rule still runs
    with env(PGMEM_STORM_N="2"):
        assert policy.storm_n() == 2


def test_a_task_far_slower_than_its_peers_is_an_outlier():
    cfg, s, an, src = source_setup()
    for i, sec in enumerate((10.0, 11.0, 10.5, 9.5, 10.2)):
        feed(src, compute(f"c{i}", sec, t=i * 20))
    drain(an)
    assert not diagnoses(s, "duration_outlier")
    feed(src, compute("slow", 95.0, t=200))
    feed(src, {**llm("l9", True), "custom_metadata": {"elapsed_ms": 9e6}})   # LLM calls are left out
    drain(an)
    out = diagnoses(s, "duration_outlier")
    assert len(out) == 1 and out[0].key == "slow" and out[0].data["context"]["action"] == "allow"
    assert policy.is_outlier([10, 11, 10, 12, 11], 100) and not policy.is_outlier([10, 11, 10, 12], 100)
    assert not policy.is_outlier([10, 10, 10, 10, 10], 100)   # no spread: nothing to compare with


def test_a_failing_detector_never_stops_the_analysis_agent():
    cfg, s, an, src = source_setup()

    def boom(*a, **k):
        raise RuntimeError("detector bug")
    an._detect_loop = boom
    feed(src, node("n1", "plan", 0), {"task_id": "e1", "subtype": "tool_call", "activity_id": "other",
                                       "status": "ERROR", "stderr": "x", "workflow_id": "w1", "campaign_id": "c1"})
    drain(an)
    assert diagnoses(s, "task_error")                         # the other rules ran


# --------------------------------------------------------------------------------------------- correlation
def test_a_finding_carries_where_it_happened():
    cfg, s, an, src = source_setup()
    feed(src, node("sim", "simulate", 0), compute("t1", 2, 1, parent="sim"))
    base.client(s, cfg, "a1").record_result("CC#N", 12.0, BAD, "t1", "w1", "c1")
    drain(an)
    d = diagnoses(s, "invalid_artifact")[0]
    assert [c["activity_id"] for c in d.data["context"]["provenance_chain"]] == ["simulate",
                                                                                 "compute_ionization_energy"]


def _error(tid, status="ERROR"):
    return {"task_id": tid, "subtype": "tool_call", "activity_id": "other_tool", "status": status, "stderr": "boom",
            "workflow_id": "w1", "campaign_id": "c1"}


def test_a_task_error_and_a_memory_failure_of_the_same_task_are_linked_in_both_orders():
    cfg, s, an, src = source_setup()
    c = base.client(s, cfg, "a1")
    c.record_failure("CCO", base.SCF, "tX", "w1", "c1")       # the memory failure first
    drain(an)
    feed(src, _error("tX"))
    drain(an)
    (te,) = diagnoses(s, "task_error")
    fid = s.by_key("M2", "CCO")[0].id
    assert fid in {e["target"] for e in s.graph.outgoing(te.id, ["DIAGNOSED_FROM"])}
    cfg2, s2, an2, src2 = source_setup()
    feed(src2, _error("tY"))                                  # the provenance record first
    drain(an2)
    base.client(s2, cfg2, "a1").record_failure("CCC", base.SCF, "tY", "w1", "c1")
    drain(an2)
    (te2,) = diagnoses(s2, "task_error")
    assert s2.by_key("M2", "CCC")[0].id in {e["target"] for e in s2.graph.outgoing(te2.id, ["DIAGNOSED_FROM"])}


# --------------------------------------------------------------------------------------------- report
def test_the_report_gives_severity_action_evidence_place_and_cause():
    with env(PGMEM_PREFLIGHT="block"):
        cfg, s, an, src = source_setup()
        feed(src, node("sim", "simulate", 0), compute("t1", 2, 1, parent="sim"))
        c = base.client(s, cfg, "a1")
        c.record_result("CC#N", 12.0, BAD, "t1", "w1", "c1")
        for m in ("CC#N", "NCC#N", "CCC#N"):                  # a pattern: three nitriles fail
            base.fail(c, m)
        base.fail(c, "CC#N")
        preflight.preflight(s, "CC#N", "a2")
        drain(an)
    rep = an.post_execution()
    f = next(x for x in rep["findings"] if x["rule"] == "invalid_artifact")
    assert {"id", "rule", "text", "problem_type", "epistemic_status", "based_on"} <= set(f)    # the old keys stay
    assert {"severity", "action", "evidence", "affected_nodes", "affected_tasks", "provenance_chain",
            "root_cause"} <= set(f)
    assert f["severity"] == "high" and f["action"] == "block" and f["evidence"] and "t1" in f["affected_tasks"]
    assert [c["activity_id"] for c in f["provenance_chain"]] == ["simulate", "compute_ionization_energy"]
    rec = next(x for x in rep["findings"] if x["rule"] == "recurring_failure")
    assert rec["root_cause"] and "explanation" in rec["root_cause"].lower()
    assert sum(rep["severity_summary"].values()) == len(rep["findings"])
    assert sum(rep["action_summary"].values()) == len(rep["findings"])
    assert rep["provenance_tree"]["tasks"] == 2 and rep["provenance_tree"]["max_depth"] >= 2
    assert rep["preflight"]["preflight_blocked"] == 1
    with tempfile.TemporaryDirectory() as out:
        md = open(write_report(rep, out)[:-5] + ".md", encoding="utf-8").read()
    assert md.index("high / block") < md.index("medium / block"), md   # most severe first
    assert "where: simulate > compute_ionization_energy" in md and "cause:" in md


# --------------------------------------------------------------------------------------------- final checks
def test_the_duration_threshold_is_the_median_plus_five_mads():
    sample = [9.0, 10.0, 11.0, 10.0, 12.0, 8.0, 10.0]         # median 10, MAD 1
    assert not policy.is_outlier(sample, 15.0) and policy.is_outlier(sample, 15.001)


def test_an_llm_call_that_asked_for_no_tools_ends_the_series():
    with env(PGMEM_STORM_N="4"):
        cfg, s, an, src = source_setup()
        feed(src, llm("a1", False), llm("a2", False), llm("a3", False), llm("b", False, has_tools=False),
             llm("a4", False), llm("a5", False), llm("a6", False))
        drain(an)
        assert not diagnoses(s, "retry_storm")
        feed(src, llm("a7", False))
        drain(an)
        (d,) = diagnoses(s, "retry_storm")
    assert [r["task_id"] for r in d.prov_refs] == ["a4", "a5", "a6", "a7"]


def test_a_failing_provenance_rule_is_retried_and_never_stops_the_agent():
    cfg, s, an, src = source_setup()
    rules, calls = an._on_provenance_rules, []

    def flaky(rec):
        calls.append(rec["task_id"])
        if rec["task_id"] == "bad" or calls.count(rec["task_id"]) == 1:
            raise RuntimeError("rule bug")
        rules(rec)
    an._on_provenance_rules = flaky
    feed(src, {**_error("bad"), "activity_id": "a"}, {**_error("later"), "activity_id": "b"})
    drain(an)
    assert [d.key for d in diagnoses(s, "task_error")] == ["b"]        # succeeded at its second try
    assert calls.count("bad") == 3 and s.r.hget(an.stats_key, "provenance_errors") == "1"


def test_malformed_records_do_not_break_processing():
    cfg, s, an, src = source_setup()
    assert not src.index.add({"task_id": ["x"]})
    feed(src, {"task_id": "m1", "subtype": "llm_call", "workflow_id": 7, "used": "{{", "generated": 3},
         {"task_id": "m2", "subtype": "langgraph_node", "workflow_id": {"a": 1}, "started_at": "soon"},
         _error("e1"))
    drain(an)
    assert diagnoses(s, "task_error")


def test_a_failed_computation_is_a_task_error_linked_to_its_memory_failure():
    cfg, s, an, src = source_setup()
    base.client(s, cfg, "a1").record_failure("CCO", base.SCF, "xtb1", "w1", "c1")
    feed(src, {**compute("xtb1", 2, sub="parsl_task"), "status": "ERROR", "stderr": base.SCF})
    drain(an)
    (d,) = diagnoses(s, "task_error")
    assert s.by_key("M2", "CCO")[0].id in {e["target"] for e in s.graph.outgoing(d.id, ["DIAGNOSED_FROM"])}


def test_llm_call_findings_name_the_failures_of_the_same_agent():
    cfg, s, an, src = source_setup()
    base.client(s, cfg, "a1").record_failure("CCO", base.SCF, "t-a1", "academy-wf", "c1")
    base.client(s, cfg, "a2").record_failure("CCC", base.SCF, "t-a2", "academy-wf2", "c1")
    with env(PGMEM_STORM_N="2"):
        feed(src, *({**llm(t, False, wf="graph-wf"), "custom_metadata": {"agent": "a1", "node": "tool_calling"}}
                    for t in ("l1", "l2", "l3")))
        drain(an)
    rep = an.post_execution()
    mine = s.by_key("M2", "CCO")[0].id
    for rule in ("llm_without_tool_calls", "retry_storm"):
        f = next(x for x in rep["findings"] if x["rule"] == rule)
        assert f["agent"] == "a1" and f["related_failures"] == [mine], f
        assert mine not in f["evidence"]                      # co-occurrence is not evidence
    f = next(x for x in rep["findings"] if x["rule"] == "llm_without_tool_calls")
    assert {"l1", "l2", "l3"} <= set(f["affected_tasks"])     # every occurrence, not only the first


def test_chains_and_trees_carry_agent_and_node_metadata():
    idx = ProvenanceIndex()
    idx.add({**node("n", "simulate", 0), "node_name": "host1", "custom_metadata": "{'node_name': 'simulate'}"})
    idx.add({**compute("c", 1, 1, parent="n", sub="parsl_task"), "agent_id": "AgentId<1>",
             "custom_metadata": {"agent": "CCO#ab", "recorded_by": "agent_process"}})
    first, second = idx.path("c")
    assert first["graph_node"] == "simulate" and first["node_name"] == "host1"
    assert second["agent"] == "CCO#ab" and second["agent_id"] == "AgentId<1>"
    assert second["custom_metadata"]["recorded_by"] == "agent_process"
    assert idx.tree()[0]["children"][0]["children"][0]["children"][0]["children"][0]["agent"] == "CCO#ab"


def test_one_campaign_root_per_campaign():
    idx = ProvenanceIndex()
    idx.add(node("a", "plan", 0))
    idx.add({**node("b", "plan", 1), "campaign_id": "c2"})
    assert [r["campaign_id"] for r in idx.tree()] == ["c1", "c2"]
    assert [r["campaign_id"] for r in idx.tree("c2")] == ["c2"]


def test_the_indexes_follow_updates_and_the_bounded_window():
    idx = ProvenanceIndex(max_records=3)
    for i, t in enumerate((5, 1, 3)):
        idx.add(node(f"n{i}", f"s{i}", t))
    assert idx.sequence("w1") == ["s1", "s2", "s0"]
    idx.add({"task_id": "n1", "started_at": "2000"})          # a later update of the same task
    assert idx.sequence("w1") == ["s2", "s0", "s1"]
    idx.add(compute("c1", 1, sub="parsl_task"))               # evicts n0
    assert idx.sequence("w1") == ["s2", "s1"] and len(idx.computations_of("c1", "CCO")) == 1
    for i in range(3):
        idx.add(llm(f"l{i}", True))
    assert idx.sequence("w1") == [] and idx.computations_of("c1", "CCO") == [] and idx.nodes_around("n1", 2) == []


def test_loops_are_found_once_when_the_whole_run_is_read_at_once():
    cfg, s, an, src = source_setup()
    names = ["plan", "simulate"] * 20 + ["plan", "tool_calling"] * 12 + ["conclude"] * 3
    feed(src, *(node(f"n{i:03}", name, i) for i, name in enumerate(names)))     # as read from a file
    drain(an)
    (d,) = diagnoses(s, "loop_detected")
    assert "tool_calling" in d.text and "plan" in d.text


def test_the_report_measures_the_overhead_of_the_analysis_agent():
    cfg, s, an, src = source_setup()
    base.fail(base.client(s, cfg, "a1"), "CCO")
    feed(src, node("n1", "plan", 0))
    drain(an)
    o = an.post_execution()["overhead"]
    assert o["event_seconds"] > 0 and o["provenance_seconds"] > 0 and o["provenance_records"] == 1
    assert o["provenance_errors"] == 0 and o["post_provenance_seconds"] == 0


def test_correlation_works_when_the_memory_rules_are_off_and_later_occurrences_are_kept():
    cfg, s, an, src = source_setup()
    an.cfg.analysis_sources = ("provenance",)
    base.client(s, cfg, "a1").record_failure("CCO", base.SCF, "xtb1", "w1", "c1")
    drain(an)
    feed(src, {**compute("xtb1", 2, sub="parsl_task"), "status": "ERROR"})
    drain(an)
    (d,) = diagnoses(s, "task_error")
    assert s.by_key("M2", "CCO")[0].id in {e["target"] for e in s.graph.outgoing(d.id, ["DIAGNOSED_FROM"])}
    cfg2, s2, an2 = base.setup()
    c = base.client(s2, cfg2, "a1")
    for i, m in enumerate(("CC#N", "NCC#N", "CCC#N", "CCCC#N")):
        c.record_failure(m, base.SCF, f"t{i}", "w1", "c1")
        drain(an2)
    f = next(x for x in an2.post_execution()["findings"] if x["rule"] == "recurring_failure")
    assert {"t0", "t1", "t2", "t3"} <= set(f["affected_tasks"]), f


def test_odd_times_and_identifiers_do_not_break_the_index_or_the_report():
    idx = ProvenanceIndex()
    for i, t in enumerate(("5", "nan", "1", "inf", "3")):
        idx.add({**node(f"n{i}", "plan", 0), "started_at": t})
    for i in range(5):
        idx.add({"task_id": f"n{i}", "started_at": str(9 - i)})
    assert len(idx.nodes("w1")) == 5
    cfg, s, an, src = source_setup()
    feed(src, {**node("m", "plan", 0), "workflow_id": {"a": 1}, "parent_task_id": ["p"]})
    drain(an)
    assert an.post_execution()["provenance_tree"]["tasks"] == 1


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print("ok  ", t.__name__)
        except Exception:  # noqa: BLE001
            failed += 1
            print("FAIL", t.__name__)
            traceback.print_exc()
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)

"""
Tests of the five-space memory and of the analysis agent, without any model (scripted LLM and embeddings) and without
xTB. Redis required.  python tests/test_pgmem.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
os.environ.setdefault("PGMEM_DOMAIN", "domains.chemistry")   # the GAIED case study
os.environ["LLM_PROVIDER"] = "scripted"           # scripted LLM and scripted embeddings

from pgmem import retrieval, verification  # noqa: E402
from pgmem.agent_client import MemoryClient, split_knowledge  # noqa: E402
from pgmem.analyzer import Analyzer  # noqa: E402
from pgmem.config import Config  # noqa: E402
from pgmem.llm import AnalysisLLM, parse_json  # noqa: E402
from pgmem.schema import ANALYST, claim, guidance, judgment, observation  # noqa: E402
from pgmem.store import MemoryStore  # noqa: E402

HOST, PORT = os.environ.get("REDIS_HOST", "localhost"), int(os.environ.get("REDIS_PORT", "6379"))
COND = {"method": "GFN2-xTB", "accuracy": 0.05, "fmax": 0.02, "max_steps": 250, "rdkit_seed": 1}
OK = {**COND, "converged": True}
SCF = "SCF not converged"
CF3 = ["CC(F)(F)F", "OCC(F)(F)F", "NCC(F)(F)F", "CCC(F)(F)F"]


class FakeSource:
    """Flowcept's online channel, fed by the test."""
    def __init__(self) -> None:
        self.pending = []

    def poll(self):
        out, self.pending = self.pending, []
        return out


class NoLLM:
    """An LLM that is down: every call fails."""
    def ask_json(self, system, user):
        raise ConnectionError("LLM unavailable")


def setup(mode: str = "full", llm=None, source=None, **cfg_kw):
    source = source if source is not None else FakeSource()
    cfg = Config(mode=mode, namespace=f"test-{time.time_ns()}", redis_host=HOST, redis_port=PORT,
                 campaign_id="c1", **cfg_kw)
    store = MemoryStore.connect(HOST, PORT, cfg.namespace)
    return cfg, store, Analyzer(store, cfg, llm=llm or AnalysisLLM("scripted"), source=source)


def client(store, cfg, name):
    return MemoryClient(store, cfg, name)


def drain(an, rounds: int = 200):
    for _ in range(rounds):
        if not an.step(block_ms=0, retry_idle_ms=0):
            break


def features_of(store, node_id):
    return [e["target"][5:] for e in store.graph.outgoing(node_id, ["ABOUT"]) if e["target"].startswith("feat:")]


def judgments(store, rule=None, kind=None):
    return [j for j in store.all("S3") if (rule is None or j.data["rule"] == rule) and (kind is None or j.kind == kind)]


def fail(c, x, error=SCF):
    return c.record_failure(x, error, f"t-{x}-{time.time_ns()}", "w1", "c1")


def value(c, x, v, cond=OK):
    return c.record_result(x, v, cond, f"t-{x}-{time.time_ns()}", "w1", "c1")


def conclude(c, items=None, proposals=None):
    if proposals is not None:
        c.record_proposals(proposals)
    text = "Conclusions." + (("\nKNOWLEDGE\n" + json.dumps(items)) if items else "")
    return c.record_conclusion(text, None)


def llm_call(agent: str, node: str, answer: str) -> dict:
    """A Flowcept record of an agent's LLM call, as GAIED's interceptor writes it."""
    return {"type": "task", "subtype": "llm_call", "task_id": f"llm-{time.time_ns()}", "ended_at": time.time(),
            "custom_metadata": {"agent": agent, "node": node}, "generated": {"response": answer}}


# ============================================================================== spaces: writers and invariants
def test_each_space_has_a_single_writer():
    cfg, s, _ = setup()
    o = observation("CCO", "CCO", 9.0, None, "", OK, "a1", 0, {"task_id": "t1"})
    s.add(o)
    j = judgment("diagnosis", "r", "k", "text", "observation", "workflow")
    s.add(j)
    for bad in (lambda: s.add(observation("CCC", "CCC", 1.0, None, "", OK, "a1", 0, {}).__class__(
                    "obs", "x", "a1")),                                                 # an agent writing S1
                lambda: s.add(judgment("diagnosis", "r", "k", "t", "observation").__class__("jdg", "x", "a1")),
                lambda: s.link(o.id, j.id, "ABOUT", ANALYST)):                           # an edge from S1 by S3
        try:
            bad()
            raise AssertionError("accepted")
        except (PermissionError, ValueError):
            pass


def test_edges_point_to_earlier_nodes_so_the_graph_is_acyclic():
    cfg, s, _ = setup()
    j1 = judgment("diagnosis", "r", "a", "first", "observation")
    s.add(j1)
    time.sleep(0.01)
    j2 = judgment("diagnosis", "r", "b", "second", "observation")
    s.add(j2)
    s.link(j2.id, j1.id, "BASED_ON", ANALYST)
    try:
        s.link(j1.id, j2.id, "BASED_ON", ANALYST)
        raise AssertionError("an edge to a newer node was accepted")
    except ValueError:
        pass


def test_nodes_are_restricted_and_observations_have_one_outcome():
    for bad in (lambda: observation("CCO", "CCO", 1.0, "scf", "", {}, "a", 0, {}),
                lambda: observation("CCO", "CCO", None, None, "", {}, "a", 0, {}),
                lambda: claim("x", "finding", "a1", 0), lambda: guidance("m", "unknown", "observation", "*", {})):
        try:
            bad()
            raise AssertionError("accepted")
        except ValueError:
            pass


def test_repeated_observations_are_merged_by_appending_their_tasks():
    cfg, s, _ = setup()
    c1, c2 = client(s, cfg, "a1"), client(s, cfg, "a2")
    assert c1.record_result("OCC", 9.5, OK, "t3", "w", "c1") == c2.record_result("CCO", 9.5, OK, "t4", "w", "c1")
    o = s.by_key("S1", "CCO")[0]
    assert [r["task_id"] for r in o.prov] == ["t3", "t4"]


def test_the_analysis_agent_subscribes_to_s1_and_s2_only():
    cfg, s, an = setup()
    assert set(an.inputs) == {s.topic("S1"), s.topic("S2")}
    a1 = client(s, cfg, "a1")
    for x in CF3[:3]:
        fail(a1, x)
    drain(an)
    before = s.r.hget(an.stats_key, "event_seconds")
    assert s.count("S3") and s.count("S5")              # it wrote judgments and guidance ...
    assert an.step(block_ms=0, retry_idle_ms=0) == 0     # ... and has nothing to react to: no loop
    assert s.r.hget(an.stats_key, "event_seconds") == before


# ============================================================================== agents: S1 and S2
def test_agent_writes_observations_episodes_and_lessons_with_their_relations():
    cfg, s, _ = setup()
    a1 = client(s, cfg, "CCO#a1")
    a1.record_proposals(["CC#N", "C1CC"])
    oid = value(a1, "CC#N", 11.2)
    fid = fail(a1, "C1CC", "SMILES parse failure")
    conclude(a1, [{"statement": "The nitrile CC#N has a high ionization energy", "epistemic_status": "observation",
                   "supporting": ["CC#N"]}])
    att = s.by_key("S2", "CCO#a1")[0]
    assert {e["target"] for e in s.graph.outgoing(att.id, ["RAN"])} == {oid, fid}
    assert set(att.data) == {"iteration", "decided_at"}                        # no copy of S1 or of Flowcept
    out = retrieval.episode_outcome(s, att)
    assert (out["computed"], out["failed"], out["values"], out["improved"]) == (2, 1, [11.2], True)
    c = s.by_key("S2", "CCO#a1|0")[0]
    assert [e["target"] for e in s.graph.outgoing(c.id, ["STATED_IN"])] == [att.id]
    assert [e["origin"] for e in s.graph.outgoing(c.id, ["SUPPORTED_BY"])] == ["llm"]
    assert features_of(s, c.id) == ["nitrile"] and "feat:nitrile" in {
        e["target"] for e in s.graph.outgoing("ent:CC#N", ["HAS_FEATURE"])}


def test_an_episode_links_what_the_agent_knew_decided_got_and_learned():
    cfg, s, an, _ = cf3_memory(3)
    a2, a3 = client(s, cfg, "CC(F)(F)F#a2"), client(s, cfg, "CCO#a3")
    a2.context("update", "x")                              # receives guidance and the procedure for CF3
    received = {g.id for g in s.all("S5")}
    a2.record_proposals(["CCCCO", "CCO"])                  # one new, one already computed by the team
    value(a2, "CCCCO", 9.9)
    a2.lookup("CCO", OK)
    conclude(a2, [{"statement": "The ionization energy of CCCCO is above 9", "epistemic_status": "observation",
                   "supporting": ["CCCCO"]}])
    ep = s.by_key("S2", "CC(F)(F)F#a2")[0]
    informed = {e["target"] for e in s.graph.outgoing(ep.id, ["INFORMED_BY"])}
    assert received & informed and any(i.startswith("proc:") for i in informed)
    ran = s.graph.outgoing(ep.id, ["RAN"])
    assert sorted(bool(e["props"].get("reused")) for e in ran) == [False, True]
    text = retrieval.describe(s, ep)
    assert "after receiving" in text and "reused CCO" in text and "lessons:" in text
    drain(an)
    other = retrieval.related_episodes(s, retrieval.build_query("try CCCCCO", ["CCCCO"]), "CCO#a3", 5)
    assert [e.id for e in other] == [ep.id]
    assert "Related episodes of the team (S2)" in a3.context("critique", "CCCCO")


def test_agents_reuse_team_results_and_see_team_failures():
    cfg, s, _ = setup()
    a1, a2 = client(s, cfg, "a1"), client(s, cfg, "a2")
    value(a1, "CCO", 9.0)
    fail(a1, "CC#N")
    assert a2.lookup("OCC", OK) == 9.0
    ex = a2.explored()
    assert "CCO (9 eV)" in ex and "CC#N" in ex


def test_basic_mode_shares_results_only():
    cfg, s, _ = setup("basic")
    a1 = client(s, cfg, "a1")
    value(a1, "CCO", 9.0)
    assert fail(a1, "CC#N") is None and a1.context("plan", "x") == "" and "failed" not in a1.explored()


def test_lock_one_computation_at_a_time_and_the_waiter_gets_the_result():
    cfg, s, _ = setup()
    a1, a2 = client(s, cfg, "a1"), client(s, cfg, "a2")

    async def run():
        v1, tok = await a1.claim_or_wait("CCO", OK)
        assert v1 is None and tok

        async def finish():
            await asyncio.sleep(0.3)
            value(a1, "CCO", 9.0)
            a1.release("CCO", tok)
        task = asyncio.create_task(finish())
        v2, tok2 = await a2.claim_or_wait("CCO", OK, poll_s=0.05)
        await task
        return v2, tok2
    assert asyncio.run(run()) == (9.0, None)


def test_lock_waiter_gets_the_failure_of_the_computation_it_waited_for():
    cfg, s, _ = setup()
    a1, a2 = client(s, cfg, "a1"), client(s, cfg, "a2")

    async def run():
        _, tok = await a1.claim_or_wait("CC#N", OK)

        async def finish():
            await asyncio.sleep(0.2)
            fail(a1, "CC#N")
            a1.release("CC#N", tok)
        task = asyncio.create_task(finish())
        try:
            await a2.claim_or_wait("CC#N", OK, poll_s=0.05)
            raise AssertionError("no failure raised")
        except RuntimeError as exc:
            assert "computed by another call" in str(exc)
        await task
    asyncio.run(run())


def test_knowledge_block_is_split_and_llm_answers_with_line_breaks_are_read():
    body, items = split_knowledge('Text.\n**KNOWLEDGE**\n[{"statement": "two\nlines"}]')
    assert body == "Text." and items == [{"statement": "two\nlines"}]
    assert split_knowledge("No block") == ("No block", [])
    assert parse_json('{"actions": "1. inspect\n2. fix"}') == {"actions": "1. inspect\n2. fix"}


# ============================================================================== reading: retrieval and routing
def cf3_memory(k=3, **cfg_kw):
    cfg, s, an = setup(**cfg_kw)
    a1 = client(s, cfg, "CCO#a1")
    for x in CF3[:k]:
        fail(a1, x)
    for x, v in (("CCO", 9.0), ("CCCO", 9.2), ("OCCO", 9.4)):
        value(a1, x, v)
    drain(an)
    return cfg, s, an, a1


def test_graph_channel_finds_what_concerns_the_feature_of_a_new_entity():
    cfg, s, _, _ = cf3_memory(2)
    q = retrieval.build_query("Next: try CCC(F)(F)F")
    hits = retrieval.retrieve(s, "S1", q, 5, ("graph",), keep=lambda n: n.kind == "failed")
    assert {n.key for n, _, _ in hits} == {"CC(F)(F)F", "OCC(F)(F)F"} and all(set(r) == {"graph"} for *_, r in hits)
    fused = retrieval.retrieve(s, "S1", retrieval.build_query("results near CCCO"), 5, ("bm25", "graph"))
    assert fused[0][0].key == "CCCO"


def test_routing_gives_each_node_the_spaces_it_needs():
    cfg, s, an, a1 = cf3_memory(3)
    a2 = client(s, cfg, "CCC(F)(F)F#a2")
    conclude(a2, proposals=["CCCO"])
    plan, crit, upd = a2.context("plan", "x"), a2.context("critique", "x"), a2.context("update", "x")
    assert "(S4)" in plan and "(S1)" in plan and "Guidance" not in plan and "Your recent" not in plan
    assert "Your recent episodes" in crit and "(S4)" not in crit and "Guidance" not in crit
    assert "Guidance from the analysis agent (S5)" in upd and "Procedures that apply now (S4)" in upd
    assert "Best results" in upd
    assert "Guidance" not in a2.context("update", "x")                   # delivered once (cursor)


def test_retrieval_is_reliability_gated_and_judgments_are_shown_only_where_agents_act():
    cfg, s, an = setup()
    a1, a2 = client(s, cfg, "CCO#a1"), client(s, cfg, "CCO#a2")
    value(a1, "CCCO", 3.0, {**COND, "converged": False})               # unreliable
    value(a1, "OCCO", 9.4)
    conclude(a1, [{"statement": "The ionization energy of OCCO is above 10", "epistemic_status": "observation"},
                  {"statement": "The ionization energy of OCCO is above 9", "epistemic_status": "observation"},
                  {"statement": "Exploring diols seems promising", "epistemic_status": "hypothesis"}])
    drain(an)
    hits = retrieval.retrieve(s, "S1", retrieval.build_query("CCCO OCCO", ["CCCO", "OCCO"]), 5, ("bm25", "graph"),
                              gated=(held := []))
    assert [n.key for n, _, _ in hits] == ["OCCO"] and len(held) == 1      # the unreliable value is held back
    team = a2.context("critique", "OCCO")
    assert "above 10" not in team and "above 9" in team and "(supported)" in team
    assert "Exploring diols seems promising" in team and "not verified" in team
    own = a1.context("critique", "OCCO")
    assert "contradicted by the results: measured 9.400 eV" in own        # its author must revise it
    ev = [e for e in s.events() if e["event"] == "context"][-2]["payload"]
    assert ev["gated"] and ev["chars"] > 0


def test_ablation_switches_remove_one_component_each():
    # no gating: the unreliable value is shown, without a mark; the analysis agent still flags it
    cfg, s, an = setup(gating=False)
    a1, a2 = client(s, cfg, "CCO#a1"), client(s, cfg, "CCO#a2")
    value(a1, "CCCO", 13.0, {**COND, "converged": False})
    value(a1, "OCCO", 9.4)
    drain(an)
    assert judgments(s, "unreliable_result")
    ctx = a2.context("plan", "CCCO OCCO")
    assert "CCCO" in ctx and "WARNING" not in ctx
    assert not [e for e in s.events() if e["event"] == "context"][-1]["payload"]["gated"]
    # no guidance: judged and consolidated, but nothing is written to S5
    cfg, s, an, _ = cf3_memory(3, guidance=False)
    assert judgments(s, "recurring_failure") and s.all("S4", ("fact",)) and not s.all("S5")
    # no goal check: no LLM task is queued for an episode
    queued = []
    for on in (True, False):
        cfg, s, an = setup(goal_check=on)
        a1 = client(s, cfg, "a1")
        value(a1, "CCO", 10.0)
        conclude(a1, [])
        an.step(block_ms=0, retry_idle_ms=0)
        an.step(block_ms=0, retry_idle_ms=0)
        queued.append(any(q.startswith("goal_check") for q in s.r.smembers(an._k("queued"))))
    assert queued == [True, False], queued


def test_on_demand_answer_reads_every_space_and_is_logged():
    cfg, s, _, _ = cf3_memory(3)
    text = client(s, cfg, "CCO#a2").answer("Have similar molecules failed?", "CCC(F)(F)F")
    assert "[S1 obs" in text and "[S4 fact" in text and "Flowcept task" in text and "[S3" not in text
    ev = [e for e in s.events() if e["event"] == "memory_query"][-1]["payload"]
    assert ev["entities"] == ["CCC(F)(F)F"] and ev["ranks"]


# ============================================================================== monitor and consolidate: failures
def test_failures_of_a_feature_warn_at_two_and_consolidate_at_k():
    cfg, s, an, _ = cf3_memory(2)
    assert [j.key for j in judgments(s, "recurring_failure")] == ["scf_not_converged|trifluoromethyl"]
    assert s.all("S5") and not s.all("S4")                               # warned, not yet established
    a1 = client(s, cfg, "CCO#a9")
    fail(a1, CF3[2])
    drain(an)
    facts = s.all("S4", ("fact",))
    assert [f.kind for f in facts] == ["failure_boundary"] and facts[0].data["failed"] == 3
    assert len(s.graph.outgoing(facts[0].id, ["PROMOTED_FROM"])) == 4    # the diagnosis and the 3 failures
    procs = s.all("S4", ("proc",))
    assert procs and s.graph.outgoing(procs[0].id, ["DERIVED_FROM"])[0]["target"] == facts[0].id
    assert retrieval.applicable(procs[0], retrieval.build_query("", ["CCCC(F)(F)F"]), s)
    expl = judgments(s, "failure_explanation")
    assert expl and all(e["origin"] == "llm" for e in s.graph.outgoing(expl[0].id, ["EXPLAINS"]))


def test_a_failure_boundary_is_withdrawn_when_its_feature_stops_failing():
    cfg, s, an, a1 = cf3_memory(3)
    b = s.all("S4", ("fact",))[0]
    for i, x in enumerate(["CCCC(F)(F)F", "OCCCC(F)(F)F", "NCCCC(F)(F)F"]):
        value(a1, x, 10.0 + i / 10)
    drain(an)
    assert retrieval.retracted(s, b.id) is not None
    assert all(not retrieval.active(s, p) for p in s.all("S4", ("proc",)))   # its procedure goes with it
    assert any("no longer holds" in g.text for g in s.all("S5"))


def test_a_new_failing_feature_gets_its_own_pattern_and_no_mixed_class_pattern():
    cfg, s, an, a1 = cf3_memory(3)
    fail(a1, "NC(=O)C[N+](=O)[O-]")                                      # the failing feature changes
    drain(an)
    assert sorted(j.key for j in judgments(s, "recurring_failure")) == ["scf_not_converged|trifluoromethyl"]
    fail(a1, "O=[N+]([O-])CC(=O)O")
    drain(an)
    assert sorted(j.key for j in judgments(s, "recurring_failure")) == [
        "scf_not_converged|nitro", "scf_not_converged|trifluoromethyl"]


def test_failures_without_a_shared_feature_give_a_class_pattern_and_a_confirmed_cause():
    cfg, s, an = setup()
    a1 = client(s, cfg, "a1")
    for x in ("C1CC", "C1CCN"):
        fail(a1, x, "SMILES parse failure")
    drain(an)
    assert [j.key for j in judgments(s, "recurring_failure")] == ["invalid_smiles|*"]
    confirmed = judgments(s, "confirmed_cause")
    assert len(confirmed) == 2 and "RDKit cannot read" in confirmed[0].text
    g = [g for g in s.all("S5") if g.data["check"].get("valid_entities")]
    assert g and "SMILES" in g[0].text


# ============================================================================== monitor: data quality and anomalies
def test_an_unreliable_result_is_flagged_left_out_and_its_dependents_reassessed():
    cfg, s, an = setup()
    a1 = client(s, cfg, "a1")
    oid = value(a1, "CCCO", 3.0, {**COND, "converged": False, "opt_steps": 3})
    conclude(a1, [{"statement": "The ionization energy of CCCO is below 5", "epistemic_status": "observation",
                   "supporting": ["CCCO"]}])
    drain(an)
    flag = judgments(s, "unreliable_result")
    assert flag and verification.StoreView(s).value("CCCO") is None
    assert "WARNING, unreliable" in retrieval.describe(s, s.get(oid))
    to_author = [g for g in s.all("S5") if g.data["target"] == "a1" and g.data["check"].get("reassess_obs")]
    assert len(to_author) == 1                                           # asked once, not twice
    v = verification.latest_verdict(s, s.by_key("S2", "a1|0")[0].id)
    assert v.data["verdict"] == "inconclusive" and "only unreliable" in v.data["reason"]


def test_an_extreme_value_with_reliable_conditions_is_not_flagged():
    cfg, s, an = setup()
    a1 = client(s, cfg, "a1")
    for i in range(10):
        value(a1, "C" * (i + 1) + "O", 10.0 + i / 20)
    value(a1, "OCCCCO", 30.0)                       # far from the others, but nothing in its conditions
    drain(an)
    assert not judgments(s, "unreliable_result") and not judgments(s, "anomalous_value")
    assert verification.StoreView(s).value("OCCCCO")[0] == 30.0


def test_impact_follows_what_rests_on_a_result_over_several_hops():
    cfg, s, an = setup()
    a1 = client(s, cfg, "a1")
    o = value(a1, "CCCO", 9.0)
    conclude(a1, [{"statement": "CCCO is promising", "epistemic_status": "hypothesis", "supporting": ["CCCO"]}])
    c = s.by_key("S2", "a1|0")[0]
    an._judge("diagnosis", "test", "k", "rests on the claim", "observation", based_on=[c.id])
    assert {d["depth"] for d in an._impact(o)} == {1, 2}


# ============================================================================== judge: verdicts
def test_checks_are_deterministic_and_the_indexes_give_the_same_verdicts():
    values = {"CCO": (10.0, "o1"), "CCC": (10.4, "o2"), "CC(F)(F)F": (12.0, "o3"), "OCC(F)(F)F": (12.4, "o4"),
              "NCC(F)(F)F": (12.2, "o5"), "CCCC": (10.2, "o6")}
    dv = verification.DictView(values, {"CCCO"})
    assert verification.check({"form": "value", "entity": "CCO", "value": 10.02}, dv)["verdict"] == "supported"
    assert verification.check({"form": "bound", "entity": "CCC", "relation": "below", "value": 10}, dv)[
        "verdict"] == "contradicted"
    assert verification.check({"form": "value", "entity": "CCCO", "value": 3.0}, dv)["verdict"] == "inconclusive"
    fe = {"form": "feature_effect", "feature": "trifluoromethyl", "direction": "increases"}
    r = verification.check(fe, dv)
    assert r["verdict"] == "supported" and r["n"] == 3, r
    # the same means with a spread group: t = 3.3 is not enough with about 2 degrees of freedom (the 5 % level of
    # Student's t, not a fixed |t| >= 2)
    spread = {**values, "CCO": (9.0, "o1"), "CCC": (11.0, "o2"), "CCCC": (10.5, "o6")}
    weak = verification.check(fe, verification.DictView(spread, set()))
    assert weak["verdict"] == "inconclusive" and "needs |t| >= 4.30" in weak["reason"], weak
    assert [verification.t_critical(d) for d in (1, 2, 4.7, 30, 200)] == [12.706, 4.303, 2.776, 2.042, 1.96]
    cfg, s, _ = setup()
    sv = verification.StoreView(s)
    for k, (v, i) in values.items():
        sv.admit(k, v, i)
    assert verification.check(fe, sv)["reason"] == r["reason"]          # sufficient statistics = full scan


def test_bounds_and_comparisons_accept_groups_of_entities():
    values = {"CC(F)(F)F": (12.0, "o1"), "OCC(F)(F)F": (12.4, "o2"), "NCC(F)(F)F": (12.2, "o3"),
              "CC#N": (11.0, "o4"), "OCC#N": (11.2, "o5"), "NCC#N": (10.9, "o6"), "CCO": (9.0, "o7")}
    dv = verification.DictView(values)
    norm = verification.normalize
    bound = norm({"form": "bound", "entity": "feature:trifluoromethyl", "relation": "above", "value": 11.5})
    assert bound["entity"] == "feature:trifluoromethyl"
    assert verification.check(bound, dv)["verdict"] == "supported"
    assert verification.check({**bound, "relation": "below"}, dv)["verdict"] == "contradicted"
    groups = norm({"form": "comparison", "a": "feature:trifluoromethyl", "relation": "higher", "b": "feature:nitrile"})
    r = verification.check(groups, dv)
    assert r["verdict"] == "supported" and r["n"] == 3 and set(r["evidence"]) == {"o1", "o2", "o3", "o4", "o5", "o6"}
    mixed = norm({"form": "comparison", "a": "CCO", "relation": "lower", "b": "feature:nitrile"})
    assert verification.check(mixed, dv)["verdict"] == "supported"
    assert norm({"form": "value", "entity": "feature:nitrile", "value": 11}) == {"form": "none"}   # one entity only
    assert norm({"form": "bound", "entity": "feature:unknown", "relation": "above", "value": 1}) == {"form": "none"}
    assert verification.entities_in_scope(groups) == ["*"]
    cfg, s, _ = setup()
    sv = verification.StoreView(s)
    for k, (v, i) in values.items():
        sv.admit(k, v, i)
        s.entity(k)
    assert verification.check(groups, sv)["reason"] == r["reason"]


def test_a_supported_group_comparison_is_promoted():
    cfg, s, an = setup()
    a1 = client(s, cfg, "a1")
    for x, v in (("CC(F)(F)F", 12.0), ("OCC(F)(F)F", 12.4), ("NCC(F)(F)F", 12.2),
                 ("CC#N", 11.0), ("OCC#N", 11.2), ("NCC#N", 10.9)):
        value(a1, x, v)
    conclude(a1, [{"statement": "Trifluoromethyl molecules have a higher ionization energy than nitriles",
                   "epistemic_status": "hypothesis"}])
    drain(an)
    c = s.by_key("S2", "a1|0")[0]
    s.r.sadd(an._k("scope", "*"), c.id)
    an._verdict(c, {"form": "comparison", "a": "feature:trifluoromethyl", "relation": "higher",
                    "b": "feature:nitrile"}, "test")
    f = [f for f in s.all("S4", ("fact",)) if f.kind == "group_statement"]
    assert f and set(features_of(s, f[0].id)) == {"trifluoromethyl", "nitrile"}


def test_statements_that_fit_no_form_are_not_sent_to_the_llm():
    cfg, s, an = setup()
    a1 = client(s, cfg, "a1")
    value(a1, "CCO", 9.5)
    conclude(a1, [{"statement": "More exploration helps", "epistemic_status": "hypothesis"},
                  {"statement": "The ionization energy of CCO is above 9.0 eV", "epistemic_status": "observation"}])
    drain(an)
    stats = s.r.hgetall(an.stats_key)
    assert float(stats["llm_calls"]) - float(stats.get("goal_checks", 0)) == 1
    verdicts = {v.data["form"]["form"]: v.data["verdict"] for v in judgments(s, kind="verdict")}
    assert verdicts == {"bound": "supported", "none": "inconclusive"}


def test_a_contradicted_statement_is_reported_to_its_author_and_assessed_next_time():
    cfg, s, an = setup()
    a1 = client(s, cfg, "a1")
    value(a1, "CCO", 9.0)
    st = {"statement": "The ionization energy of CCO is above 10", "epistemic_status": "observation"}
    conclude(a1, [st], proposals=["CCO"])
    drain(an)
    g = [g for g in s.all("S5") if g.data["check"].get("revise_claim")]
    assert g and g[0].data["target"] == "a1"
    a1.context("update", "x")                                           # delivered
    conclude(a1, [st], proposals=["CCCCO"])                             # restated: not applied
    drain(an)
    a = judgments(s, "assessment")
    assert a and a[0].data["applied"] is False


def test_a_new_result_rechecks_only_the_statements_in_its_scope():
    cfg, s, an = setup()
    a1 = client(s, cfg, "a1")
    conclude(a1, [{"statement": "The ionization energy of CCO is above 9", "epistemic_status": "hypothesis"}])
    drain(an)
    c = s.by_key("S2", "a1|0")[0]
    assert verification.latest_verdict(s, c.id).data["verdict"] == "inconclusive"
    value(a1, "CCCC", 9.0)                                              # out of scope: no new verdict
    drain(an)
    assert len(judgments(s, kind="verdict")) == 1
    value(a1, "CCO", 9.5)
    drain(an)
    v = verification.latest_verdict(s, c.id)
    assert v.data["verdict"] == "supported" and v.data["previous"] == "inconclusive"


def test_a_supported_feature_effect_is_promoted_with_k_results_and_withdrawn_later():
    cfg, s, an = setup()
    a1 = client(s, cfg, "a1")
    for x, v in (("CC(F)(F)F", 12.0), ("OCC(F)(F)F", 12.4), ("NCC(F)(F)F", 12.2),
                 ("CCO", 9.0), ("CCC", 9.3), ("CCCC", 9.1)):
        value(a1, x, v)
    conclude(a1, [{"statement": "A trifluoromethyl group increases the ionization energy",
                   "epistemic_status": "hypothesis"}])
    drain(an)
    c = s.by_key("S2", "a1|0")[0]
    form = {"form": "feature_effect", "feature": "trifluoromethyl", "direction": "increases"}
    s.r.sadd(an._k("scope", "*"), c.id)
    an._verdict(c, form, "test")                                        # the form the LLM would give
    f = [f for f in s.all("S4", ("fact",)) if f.kind == "feature_effect"]
    assert f and retrieval.active(s, f[0]) and len(s.graph.outgoing(f[0].id, ["PROMOTED_FROM"])) == 2
    for x, v in (("CCC(F)(F)F", 6.0), ("CCCC(F)(F)F", 6.2), ("OCCCC(F)(F)F", 6.1), ("NCCCC(F)(F)F", 6.3)):
        value(a1, x, v)
    drain(an)
    assert retrieval.retracted(s, f[0].id) is not None
    assert any("withdrawn" in g.text for g in s.all("S5"))


# ============================================================================== prescribe and assess
def test_guidance_is_assessed_once_on_the_next_proposals_and_their_outcome():
    cfg, s, an, _ = cf3_memory(2)
    a2, a3 = client(s, cfg, "CCO#a2"), client(s, cfg, "CCO#a3")
    a2.context("update", "x")
    a3.context("update", "x")
    a2.record_proposals(["CCC(F)(F)F"])
    fail(a2, "CCC(F)(F)F")
    conclude(a2)
    a3.record_proposals(["CCCCO"])
    value(a3, "CCCCO", 9.9)
    conclude(a3)
    drain(an)
    by_agent = {j.data["agent"]: j.data for j in judgments(s, "assessment")
                if j.data["agent"] in ("CCO#a2", "CCO#a3")}
    assert by_agent["CCO#a2"]["applied"] is False and by_agent["CCO#a3"] == {
        **by_agent["CCO#a3"], "applied": True, "effective": True}


def test_a_procedure_that_stops_working_is_withdrawn():
    cfg, s, an, _ = cf3_memory(3)
    p = s.all("S4", ("proc",))[0]
    good, bad = client(s, cfg, "CC(F)(F)F#a5"), client(s, cfg, "CC(F)(F)F#a6")
    good.context("update", "x")
    bad.context("update", "x")
    good.record_proposals(["CCCCO"])
    value(good, "CCCCO", 9.9)
    conclude(good)
    drain(an)
    assert retrieval.record(s, p.id).get("effective") == 1
    bad.record_proposals(["NC(=O)C[N+](=O)[O-]"])
    fail(bad, "NC(=O)C[N+](=O)[O-]")                                     # the failing feature changed
    conclude(bad)
    drain(an)
    assert retrieval.retracted(s, p.id) is not None and judgments(s, "procedure_no_longer_effective")


def test_analysis_work_is_not_lost_when_the_llm_is_unavailable():
    cfg, s, an = setup(llm=NoLLM())
    a1 = client(s, cfg, "a1")
    for x in CF3[:2]:
        fail(a1, x)
    drain(an)
    assert judgments(s, "recurring_failure") and not judgments(s, "failure_explanation")   # rules done, LLM pending
    an.llm = AnalysisLLM("scripted")
    drain(an)
    assert judgments(s, "failure_explanation")


# ============================================================================== goal
def test_goal_is_written_once_and_starts_the_analysis_prompts():
    cfg, store, an = setup()
    store.set_goal("raise the ionization energy")
    store.set_goal(cfg.goal)                                              # written once: the first one stays
    assert store.goal() == "raise the ionization energy"

    class Recording:
        def __init__(self):
            self.users = []

        def ask_json(self, system, user):
            self.users.append(user)
            return AnalysisLLM("scripted").ask_json(system, user)
    an.llm = Recording()
    a1 = client(store, cfg, "a1")
    for x in CF3[:2]:
        fail(a1, x)
    drain(an)
    assert an.llm.users and an.llm.users[0].startswith("Campaign goal: raise the ionization energy")


def test_quotes_are_matched_without_threshold():
    from pgmem.goal import quoted_in
    text = "Plan: we now aim at the **lowest** ionization energy, to compare."
    assert quoted_in("we now aim at the lowest ionization energy", text)
    assert not quoted_in("we now aim at the highest ionization energy", text)
    assert not quoted_in("lowest", text)


def _iteration(c, results, plan, an=None):
    """One iteration of an agent; its plan and conclusions reach the analysis agent through Flowcept's records."""
    if an is not None:
        an.source.pending.append(llm_call(c.agent, "update", plan))
    time.sleep(0.01)
    c.record_proposals([x for x, _ in results])
    for x, v in results:
        value(c, x, v)
    if an is not None:
        an.source.pending.append(llm_call(c.agent, "conclude", "Conclusions."))
    time.sleep(0.01)
    c.record_conclusion("Conclusions.", None)


def test_results_moving_away_from_the_goal_are_observed():
    cfg, s, an = setup()
    a1 = client(s, cfg, "a1")
    for i, v in enumerate((12.0, 11.0, 10.0)):
        _iteration(a1, [("C" * (i + 2) + "O", v)], "Plan: higher values.")
    drain(an)
    assert judgments(s, "moving_away_from_goal")


def test_goal_drift_needs_a_quote_and_its_reminder_is_assessed_next_time():
    cfg, s, an = setup()
    a1 = client(s, cfg, "a1")
    _iteration(a1, [("CCO", 12.0)], "Plan: find the molecule with the lowest ionization energy.", an)
    drain(an)
    d = judgments(s, "goal_drift")
    assert d and d[0].data["epistemic_status"] == "hypothesis"
    assert [r["subtype"] for r in d[0].prov] == ["llm_call", "llm_call"]   # read from Flowcept, not the memory
    g = [g for g in s.all("S5") if g.data["check"].get("goal_drift")]
    assert g and g[0].data["target"] == "a1"
    a1.context("update", "x")
    _iteration(a1, [("CCCO", 13.0)], "Plan: higher values.", an)
    drain(an)
    a = [j for j in judgments(s, "assessment") if g[0].id in j.key]
    assert a and a[0].data["applied"] is True and a[0].data["effective"] is True


def test_a_drift_whose_quote_is_not_in_the_agent_text_is_not_kept():
    class Inventing:
        def ask_json(self, system, user):
            return {"aligned": False, "quote": "we now minimize the ionization energy", "reason": "-"}
    cfg, s, an = setup(llm=Inventing())
    _iteration(client(s, cfg, "a1"), [("CCO", 12.0)], "Plan: propose molecules with a higher ionization energy.", an)
    drain(an)
    assert not judgments(s, "goal_drift") and float(s.r.hget(an.stats_key, "goal_drift_unquoted")) == 1


# ============================================================================== provenance and evaluation support
def test_an_agent_that_uses_an_unreliable_result_in_its_answer_is_asked_to_reassess():
    cfg, s, an = setup()
    a1 = client(s, cfg, "a1")
    value(a1, "CCCO", 3.0, {**COND, "converged": False, "opt_steps": 3})
    drain(an)
    an.source.pending.append(llm_call("a1", "conclude", "CCCO has the lowest value, 3.0 eV, so short alcohols win."))
    an.source.pending.append(llm_call("a2", "update", "Next, try CCCCO and OCCO."))      # does not use it
    drain(an)
    used = judgments(s, "unreliable_result_used")
    assert [j.key.split("|")[0] for j in used] == ["a1"] and used[0].prov[0]["subtype"] == "llm_call"
    g = [g for g in s.all("S5") if g.data["target"] == "a1" and "Reassess" in g.text]
    assert len(g) == 1 and float(s.r.hget(an.stats_key, "provenance_records")) == 2


def test_the_goal_check_waits_for_the_provenance_of_the_iteration():
    cfg, s, an = setup()
    a1 = client(s, cfg, "a1")
    _iteration(a1, [("CCO", 12.0)], "", None)                           # no Flowcept record yet
    drain(an)
    assert not s.r.hget(an.stats_key, "goal_checks")                    # left pending, not judged blind


def test_faults_follow_the_file_rewritten_during_a_run_with_the_ordinary_message():
    from evaluation import faults
    log, spec = tempfile.mktemp(), tempfile.mktemp()
    json.dump({"phase": 0, "fail": {"smarts": "C#N"}}, open(spec, "w"))
    os.environ.update({"PGMEM_FAULTS_LOG": log, "PGMEM_FAULTS": spec})
    try:
        def run(smi):
            try:
                faults.before(smi)
                return "ok"
            except RuntimeError as exc:
                return str(exc)
        first = [run("CC#N"), run("CC(F)(F)F")]
        json.dump({"phase": 1, "fail": {"smarts": "[CX4](F)(F)F"}}, open(spec, "w"))
        second = [run("CC#N"), run("CC(F)(F)F")]
        assert first == [SCF, "ok"] and second == ["ok", SCF], (first, second)
    finally:
        os.environ.pop("PGMEM_FAULTS")
        os.environ.pop("PGMEM_FAULTS_LOG")


def test_coverage_faults_reach_one_agent_prompt_and_mark_results_unconverged():
    from evaluation import faults
    log = tempfile.mktemp()
    rule = {"case": "goal_drift", "seed": "CCO", "node": "update", "calls": [2], "text": "Aim lower."}
    os.environ.update({"PGMEM_FAULTS_LOG": log, "PGMEM_FAULTS": json.dumps(
        {"prompt": rule, "unconverged": {"fraction": 1.0, "salt": "u", "value": -1.5}})})
    try:
        got = [faults.prompt("update", "CCO#a1"), faults.prompt("update", "CCO#a1"), faults.prompt("update", "CCO#a1"),
               faults.prompt("update", "CN#b2"), faults.prompt("plan", "CCO#a1")]
        assert got == ["", "\n\nAim lower.", "", "", ""], got
        info = {"converged": True}
        assert faults.after("CCO", 10.0, info) == 8.5 and info["converged"] is False
        logged = [json.loads(line) for line in open(log)]
        assert [(e["fault"], e.get("call") or e.get("key")) for e in logged] == [("prompt", 2), ("unconverged", "CCO")]
    finally:
        os.environ.pop("PGMEM_FAULTS")
        os.environ.pop("PGMEM_FAULTS_LOG")


def test_reasoning_on_unreliable_results_is_read_from_the_provenance_in_every_condition():
    from evaluation.metrics import reasoning_on_unreliable
    comps = [{"_ok": True, "used": {"smiles": "CCO"}, "ended_at": 10.0,
              "generated": {"ionization_energy": 12.0, "conditions": {"converged": False}}},
             {"_ok": True, "used": {"smiles": "CCN"}, "ended_at": 11.0,
              "generated": {"ionization_energy": 11.0, "conditions": {"converged": True}}}]

    def answer(node, t, text):
        return {"subtype": "llm_call", "custom_metadata": {"node": node}, "ended_at": t,
                "generated": {"response": text}}
    tasks = {1: answer("plan", 5.0, "try CCO"),             # before the result: not counted
             2: answer("update", 20.0, "CCO is the best so far"),
             3: answer("critique", 21.0, "CCN looks fine"),
             4: answer("conclude", 22.0, "CCO reached 12 eV"),   # GAIED shows the value here in every condition
             5: answer("tool_calling", 23.0, "CCO")}
    m = reasoning_on_unreliable(comps, tasks)
    assert (m["unreliable_results"], m["reasoning_after_unreliable"], m["reasoning_citing_unreliable"]) == (1, 2, 1), m


def test_every_condition_of_the_evaluation_is_a_valid_configuration():
    from evaluation.config import CONDITIONS, SCENARIOS
    assert "injected" not in json.dumps(SCENARIOS).lower()
    for c in CONDITIONS.values():
        old = dict(os.environ)
        os.environ.update(c["env"])
        try:
            Config.from_env()
        finally:
            os.environ.clear()
            os.environ.update(old)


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

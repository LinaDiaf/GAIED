"""
Tests of the campaign's candidates (what counts as a molecule for the goal) and of the analysis agent's strategy
advice (LLM recommendations checked by code against the results), with a scripted LLM and without xTB.
Needs Redis (REDIS_HOST / REDIS_PORT). Run: python tests/test_strategy.py
"""
from __future__ import annotations

import asyncio
import os
import sys
import traceback
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pgmem import ROOT, client, conclude, drain, judgments, setup, value  # noqa: E402

from pgmem.llm import ADVISE_STRATEGY, AnalysisLLM  # noqa: E402

# reliable results of one agent: the trifluoromethyl molecules are the best, the nitriles the worst
CF3_HIGH = [("CC(F)(F)F", 15.5), ("OCC(F)(F)F", 15.0)]
NITRILE_LOW = [("CC#N", 10.0), ("CCC#N", 10.2), ("CCCC#N", 10.1)]    # k = 3 results: enough to abandon nitriles
ALCOHOL_MID = [("CCO", 12.0), ("CCCO", 12.3)]


class FixedAdvice:
    """An LLM whose strategy advice is given by the test; every other answer is the scripted one."""
    def __init__(self, recommendations: list) -> None:
        self.recs, self.scripted = recommendations, AnalysisLLM("scripted")

    def ask_json(self, system, user):
        if system == ADVISE_STRATEGY:
            return {"recommendations": self.recs}
        return self.scripted.ask_json(system, user)


def stagnating(llm=None, **cfg_kw):
    """One agent whose best result does not improve for two iterations after the first one."""
    cfg_kw = {"advice_stagnation": 2, "advice_min_results": 4, "advice_every": 0, "goal_check": False, **cfg_kw}
    cfg, s, an = setup(llm=llm, **cfg_kw)
    a1 = client(s, cfg, "CNC(N)=O#a1")
    for batch in (CF3_HIGH, [NITRILE_LOW[0], ALCOHOL_MID[0]], [NITRILE_LOW[1], NITRILE_LOW[2], ALCOHOL_MID[1]]):
        a1.record_proposals([x for x, _ in batch])
        for x, v in batch:
            value(a1, x, v)
        conclude(a1)
        drain(an)
    return cfg, s, an, a1


def strategy_guidance(s, target=None):
    return [g for g in s.all("S5") if g.data["problem_type"] == "strategy"
            and (target is None or g.data["target"] == target)]


# ============================================================================== the campaign's candidates
def test_isolated_atoms_ions_and_very_small_molecules_are_not_candidates():
    from domains.chemistry import CANDIDATE_RULE, candidate_issue
    from pgmem.domain import DOMAIN
    for x in ("[He]", "[Ne]", "[F]", "O", "C", "N#N", "C=O", "[Na+].[Cl-]", "O=S(=O)([O-])C(F)(F)F"):
        assert candidate_issue(x) is not None, x
    for x in ("CC(F)(F)F", "CNC(N)=O", "O=C(OC(F)(F)F)OC(F)(F)F", "c1ccccc1"):
        assert candidate_issue(x) is None, x
    assert candidate_issue("not a smiles((") is None          # left to the workflow: an invalid SMILES
    assert CANDIDATE_RULE in DOMAIN.default_goal


def test_gaied_tool_refuses_a_non_candidate_without_computing():
    from test_pgmem_agent_loop import install_xtb_stub
    install_xtb_stub()
    sys.path.insert(0, os.path.join(ROOT, "docker"))
    from mol_design_agents import XTBSimulationAgent
    stub = types.SimpleNamespace(molecule_cache={})           # nothing else is touched before the check
    try:
        asyncio.run(XTBSimulationAgent.compute_ionization_energy(stub, "[He]"))
    except ValueError as exc:
        assert "not a candidate" in str(exc) and "heavy" in str(exc)
    else:
        raise AssertionError("[He] was not refused")
    assert stub.molecule_cache == {}


# ============================================================================== strategy advice
def test_stagnation_gives_advice_that_the_results_allow():
    cfg, s, an, a1 = stagnating()
    d = judgments(s, "stagnation")
    assert len(d) == 1 and d[0].data["problem_type"] == "strategy"
    kept = {(r["action"], tuple(r["features"])) for r in d[0].data["recommendations"]}
    assert kept == {("refine", ("trifluoromethyl",)), ("abandon", ("nitrile",))}
    gs = strategy_guidance(s, a1.agent)
    assert len(gs) == 2 and all(g.data["epistemic_status"] == "hypothesis" for g in gs)
    refine = next(g for g in gs if g.data["check"]["advice"] == "refine")
    assert "mean 15.25 over 2" in refine.text and refine.data["check"]["baseline_best"] == 15.5
    assert int(float(s.r.hget(an.stats_key, "advice_kept"))) == 2


def test_advice_the_results_do_not_allow_is_rejected_with_its_reason():
    recs = [{"action": "abandon", "features": ["trifluoromethyl"], "reason": "x"},     # the best direction
            {"action": "explore", "features": ["unknown_group"]},                       # not a feature
            {"action": "explore", "examples": ["[He]", "CC(F)(F)F"]},                  # atom; already computed
            {"action": "jump", "features": ["nitrile"]}]                                # not an action
    cfg, s, an, a1 = stagnating(llm=FixedAdvice(recs))
    d = judgments(s, "stagnation")[0]
    assert d.data["recommendations"] == [] and not strategy_guidance(s)
    why = [r["why"] for r in d.data["rejected"]]
    assert any("not shown to be poorer" in w for w in why) and any("unknown" in w for w in why)
    assert any("no new candidate" in w for w in why) and any("unknown action" in w for w in why)


def test_advice_is_assessed_on_the_next_iteration():
    cfg, s, an, a1 = stagnating(llm=FixedAdvice([
        {"action": "explore", "features": ["trifluoromethyl"], "examples": ["NCC(F)(F)F"], "reason": "best mean"}]))
    assert "Strategy advice (explore)" in a1.context("update", "next")           # delivered to the agent
    a1.record_proposals(["NCC(F)(F)F"])
    value(a1, "NCC(F)(F)F", 16.0)                                                   # a new best: 16.0 > 15.5
    conclude(a1)
    drain(an)
    g = strategy_guidance(s, a1.agent)[0]
    got = [j.data for j in judgments(s, "assessment") if g.id in j.text]
    assert got and got[0]["applied"] is True and got[0]["effective"] is True



def test_advice_followed_by_one_proposal_out_of_three_is_not_applied():
    cfg, s, an, a1 = stagnating(llm=FixedAdvice([
        {"action": "explore", "features": ["trifluoromethyl"], "examples": ["NCC(F)(F)F"], "reason": "best mean"}]))
    a1.context("update", "next")
    batch = [("NCC(F)(F)F", 16.0), ("CCCCCCO", 11.0), ("CCCCCCCO", 11.1)]      # one of three follows the advice
    a1.record_proposals([x for x, _ in batch])
    for x, v in batch:
        value(a1, x, v)
    conclude(a1)
    drain(an)
    g = strategy_guidance(s, a1.agent)[0]
    got = [j.data for j in judgments(s, "assessment") if g.id in j.text]
    assert got and got[0]["applied"] is False


def _stagnate_again(s, an, a1, deliver: bool) -> None:
    """Two more iterations without a new best (after the advice was delivered, or not)."""
    if deliver:
        a1.context("update", "next")
    for x, v in (("CCCCO", 11.0), ("CCCCCO", 11.1)):
        a1.record_proposals([x])
        value(a1, x, v)
        conclude(a1)
        drain(an)


def test_the_same_advice_is_given_again_as_a_reminder_not_created_twice():
    same = [{"action": "refine", "features": ["trifluoromethyl"], "reason": "best mean"}]
    cfg, s, an, a1 = stagnating(llm=FixedAdvice(same))
    _stagnate_again(s, an, a1, deliver=True)                  # delivered, assessed, then a second stagnation
    gs = strategy_guidance(s, a1.agent)
    assert len(gs) == 1 and s.guidance_round(gs[0].id) == 2     # one guidance, delivered a second time
    assert len(judgments(s, "stagnation")) == 2
    assert int(float(s.r.hget(an.stats_key, "advice_reminded"))) == 1
    text = a1.context("update", "again")
    assert "REMINDER (given 2 times, still relevant): Strategy advice (refine)" in text
    assert "REMINDER" not in a1.context("update", "once more")   # read once, like new guidance
    a1.record_proposals(["NCC(F)(F)F"])
    value(a1, "NCC(F)(F)F", 16.0)
    conclude(a1)
    drain(an)
    rounds = [j.data for j in judgments(s, "assessment") if gs[0].id in j.text]
    assert len(rounds) == 2 and rounds[-1]["applied"] is True and rounds[-1]["effective"] is True


def test_advice_not_yet_followed_is_neither_repeated_nor_reminded():
    same = [{"action": "refine", "features": ["trifluoromethyl"], "reason": "best mean"}]
    cfg, s, an, a1 = stagnating(llm=FixedAdvice(same))
    _stagnate_again(s, an, a1, deliver=False)                 # never delivered: the agent had no chance yet
    gs = strategy_guidance(s, a1.agent)
    assert len(gs) == 1 and s.guidance_round(gs[0].id) == 1
    second = judgments(s, "stagnation")
    assert len(second) == 2 and second[-1].data["recommendations"][0]["waiting"] == gs[0].id


def test_the_team_strategy_is_reviewed_every_n_new_results():
    cfg, s, an = setup(advice_every=3, advice_min_results=4, advice_stagnation=0, goal_check=False)
    a1 = client(s, cfg, "CNC(N)=O#a1")
    for x, v in CF3_HIGH + NITRILE_LOW[:2] + ALCOHOL_MID:
        value(a1, x, v)
    drain(an)
    reviews = judgments(s, "strategy_review")
    assert len(reviews) == 1                     # 6 results: due at 3 (too few) and at 6
    assert strategy_guidance(s, "*") and not judgments(s, "stagnation")


def test_no_advice_when_switched_off():
    cfg, s, an, a1 = stagnating(advice=False)
    assert not judgments(s, "stagnation") and not strategy_guidance(s)


def test_the_evaluation_has_an_ablation_without_advice():
    from evaluation.config import CONDITIONS, DESIGN, SCENARIOS
    assert DESIGN.startswith("pgmem-v4.3") and CONDITIONS["full_no_advice"]["env"]["PGMEM_ADVICE"] == "0"
    assert "full_no_advice" in SCENARIOS["autonomous"]["ablations"]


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

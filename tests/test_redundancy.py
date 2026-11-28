"""
Tests of the handling of redundancy: paraphrased statements merged into the team's statement (pgmem/dedup.py), and
guidance created once per request and delivered again while it is not applied or not effective. Scripted LLM and
scripted embeddings (bag of words), no xTB. Needs Redis (REDIS_HOST / REDIS_PORT). Run: python tests/test_redundancy.py
"""
from __future__ import annotations

import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pgmem import OK, client, conclude, drain, nitrile_memory, setup  # noqa: E402

from pgmem import dedup  # noqa: E402
from pgmem.embeddings import _scripted  # noqa: E402


def say(c, statement, molecules=("CCO",), status="observation"):
    """An agent's conclusion with one statement citing its evidence."""
    return conclude(c, [{"statement": statement, "epistemic_status": status, "supporting_molecules": list(molecules)}])


def claims(s):
    return s.all("claims")


# --------------------------------------------------------------------------------------------- statements
def test_a_paraphrase_is_merged_into_the_teams_statement():
    cfg, s, an = setup()
    a1, a2 = client(s, cfg, "CCO#a1"), client(s, cfg, "CCN#a2")
    a1.record_result("CCO", 10.5, OK, "t1", "w1", "c1")
    say(a1, "The xTB computed ionization energy of CCO is 10.5 eV in the gas phase")
    say(a2, "The xTB calculated ionization energy of CCO is 10.5 eV in the gas phase")
    drain(an)
    ks = claims(s)
    assert len(ks) == 1 and ks[0].author == "CCO#a1"
    h = ks[0].history[-1]
    assert h["change"] == "merged paraphrase" and h["by"] == "CCN#a2" and "calculated" in h["text"]
    assert h["similarity"] >= cfg.claim_similarity
    assert len(s.all_verifications()) == 1                    # one statement, one verdict


def test_statements_that_differ_in_substance_are_not_merged():
    cfg, s, an = setup()
    a1, a2 = client(s, cfg, "CCO#a1"), client(s, cfg, "CCN#a2")
    for m, v in (("CCO", 10.5), ("CCN", 9.8)):
        a1.record_result(m, v, OK, f"t-{m}", "w1", "c1")
    pairs = [
        # another number
        ("The xTB computed ionization energy of CCO is 10.5 eV in the gas phase",
         "The xTB computed ionization energy of CCO is 11.2 eV in the gas phase", ("CCO",), ("CCO",)),
        # a negation
        ("Adding a hydroxyl group to CCO increases its ionization energy in this series",
         "Adding a hydroxyl group to CCO does not increase its ionization energy in this series", ("CCO",), ("CCO",)),
        # the two sides of a comparison swapped
        ("CCO has a higher ionization energy than CCN in the xTB results",
         "CCN has a higher ionization energy than CCO in the xTB results", ("CCO", "CCN"), ("CCO", "CCN")),
        # other molecules
        ("The xTB computed ionization energy of this alcohol is high in the gas phase",
         "The xTB computed ionization energy of this amine is high in the gas phase", ("CCO",), ("CCN",)),
    ]
    for first, second, m1, m2 in pairs:
        before = len(claims(s))
        say(a1, first, m1)
        say(a2, second, m2)
        assert len(claims(s)) == before + 2, (first, second)
    say(a1, "The ionization energy of CCO may rise with fluorination of the chain", status="hypothesis")
    say(a2, "The ionization energy of CCO might rise with fluorination of the chain", status="observation")
    assert len(claims(s)) == len(pairs) * 2 + 2                # another epistemic status


def test_the_guards_hold_where_embeddings_cannot_tell():
    swapped = ("CCO has a higher ionization energy than CCN", "CCN has a higher ionization energy than CCO")
    vec = lambda t: _scripted(t)                              # noqa: E731
    from pgmem.embeddings import cosine
    assert cosine(vec(swapped[0]), vec(swapped[1])) > 0.99    # same words: the embeddings alone would merge them
    new = {"text": swapped[0], "status": "observation", "molecules": {"CCO", "CCN"}, "motifs": set()}
    old = {**new, "text": swapped[1]}
    assert dedup.same_claim(new, old, vec, 0.9) is None
    assert dedup.numbers("c1ccccc1 has 9.24 eV, CC#N 12") == frozenset({9.24, 12.0})
    assert dedup.polarity("does not increase") == (True, frozenset({"up"}))


def test_exact_duplicates_are_still_merged_and_paraphrase_detection_can_be_switched_off():
    cfg, s, an = setup(claim_dedup=False)
    a1, a2 = client(s, cfg, "CCO#a1"), client(s, cfg, "CCN#a2")
    a1.record_result("CCO", 10.5, OK, "t1", "w1", "c1")
    say(a1, "The xTB computed ionization energy of CCO is 10.5 eV in the gas phase")
    say(a2, "The xTB computed ionization energy of CCO is 10.5 eV in the gas phase.")
    say(a2, "The xTB calculated ionization energy of CCO is 10.5 eV in the gas phase")
    ks = claims(s)
    assert len(ks) == 2 and any(h["change"] == "merged duplicate" for k in ks for h in k.history)


# --------------------------------------------------------------------------------------------- guidance
def nitrile_guidance(s):
    return [g for g in s.all_guidance() if g.check.get("motif") == "nitrile"][0]


def test_guidance_not_applied_is_delivered_again_as_a_reminder():
    cfg, s, an, a1 = nitrile_memory()
    a2 = client(s, cfg, "CCN#a2")
    a2.context("plan", "next molecules")                     # "avoid nitriles" delivered (round 1)
    conclude(a2, proposals=["CCCC#N"])                       # a nitrile proposed again: not applied
    drain(an)
    g = nitrile_guidance(s)
    assert g.round_for(a2.agent) == 2 and g.reminders[-1]["reason"] == "not applied"
    text = a2.context("plan", "next molecules")              # delivered again, as a reminder
    assert "REMINDER (delivery 2, not applied): Computations of molecules with a nitrile group" in text
    assert "REMINDER" not in a2.context("plan", "again")     # once per round
    conclude(a2, proposals=["CCCO"])                         # applied this time
    a2.record_result("CCCO", 9.3, OK, "t-a2", "w1", "c1")
    conclude(a2, proposals=["CCCCO"])
    drain(an)
    g = nitrile_guidance(s)
    judged = sorted((e["props"]["round"], e["props"]["applied"]) for e in s.graph.outgoing(g.id, ["APPLIED_IN"])
                    if e["props"]["agent"] == a2.agent)
    assert judged == [(1, False), (2, True)] and g.round_for(a2.agent) == 2      # no further reminder
    assert [d["round"] for d in g.deliveries(a2.agent)] == [1, 2]


def test_the_same_request_is_not_created_twice_and_waits_for_its_judgement():
    cfg, s, an = setup()
    a1 = client(s, cfg, "CCO#a1")
    a1.record_result("CCO", 9.0, OK, "t1", "w1", "c1")
    conclude(a1, proposals=["CCO"])                          # proposes what the team measured
    conclude(a1, proposals=["CCO"])                          # again, before receiving the guidance
    drain(an)
    asked = [g for g in s.all_guidance() if g.target == a1.agent and "CCO" in g.check.get("avoid_keys", [])]
    assert len(asked) == 1 and asked[0].round_for(a1.agent) == 1 and not asked[0].reminders   # waits, not stacked
    a1.context("plan", "next")                               # delivered
    conclude(a1, proposals=["CCO"])                          # not applied: delivered again (one reminder, not two)
    drain(an)
    asked = [g for g in s.all_guidance() if g.target == a1.agent and "CCO" in g.check.get("avoid_keys", [])]
    assert len(asked) == 1 and asked[0].round_for(a1.agent) == 2 and len(asked[0].reminders) == 1
    assert int(s.r.hget(an.stats_key, "guidance_reminders")) == sum(len(g.reminders) for g in s.all_guidance())


def test_applied_and_effective_guidance_is_not_repeated():
    cfg, s, an, a1 = nitrile_memory()
    a2 = client(s, cfg, "CCN#a2")
    a2.context("plan", "next molecules")
    conclude(a2, proposals=["CCCO"])
    a2.record_result("CCCO", 9.3, OK, "t-a2", "w1", "c1")
    conclude(a2, proposals=["CCCCO"])
    drain(an)
    g = nitrile_guidance(s)
    assert g.round_for(a2.agent) == 1 and not g.reminders
    assert all(e["props"]["applied"] for e in s.graph.outgoing(g.id, ["APPLIED_IN"]))


def test_reminders_are_counted_by_the_evaluation():
    import tempfile
    from evaluation.metrics import run_metrics
    cfg, s, an, a1 = nitrile_memory()
    a2 = client(s, cfg, "CCN#a2")
    a2.context("plan", "next")
    conclude(a2, proposals=["CCCC#N"])
    drain(an)
    a2.context("plan", "next")
    say(a1, "The xTB computed ionization energy of CCO is 9.0 eV in the gas phase")
    say(a2, "The xTB calculated ionization energy of CCO is 9.0 eV in the gas phase")
    d = tempfile.mkdtemp()
    json.dump(s.export(), open(os.path.join(d, "memory.json"), "w"), default=str)
    json.dump({"run_id": "r", "scenario": "redundant_computations", "condition": "full", "repetition": 1,
               "status": "ok", "seeds": "CCO,CCN", "max_iterations": 3, "started_at": 0, "ended_at": 1}, open(os.path.join(d, "meta.json"), "w"))
    for f in ("provenance.jsonl", "faults.jsonl"):
        open(os.path.join(d, f), "w").close()
    m = run_metrics(d)
    assert m["guidance_reminders"] == 1 and m["statements_paraphrases_merged"] == 1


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

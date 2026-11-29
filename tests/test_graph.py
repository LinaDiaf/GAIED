"""
Tests of the graph of relations (pgmem/graph.py) on a real Redis server: creation, lookup in both directions,
traversal across the spaces, filtering, duplicates, the invariants, deletion. Run: python tests/test_graph.py
"""
from __future__ import annotations

import os
import sys
import time
import traceback

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
os.environ.setdefault("PGMEM_DOMAIN", "domains.chemistry")   # the GAIED case study

from pgmem.schema import ANALYST, CODE, claim, fact, judgment, observation, procedure  # noqa: E402
from pgmem.store import MemoryStore  # noqa: E402

HOST, PORT = os.environ.get("REDIS_HOST", "localhost"), int(os.environ.get("REDIS_PORT", "6379"))
COND = {"method": "GFN2-xTB", "converged": True}


def store() -> MemoryStore:
    return MemoryStore.connect(HOST, PORT, f"test-graph-{time.time_ns()}")


def chain(s: MemoryStore):
    """observation <- statement (cited) <- fact (promoted) <- procedure (justified), and a failure the procedure's
    boundary was promoted from: r, k, f, p are the observation, the claim, the failure and the procedure."""
    r = s.add(observation("CC#N", "CC#N", 12.0, None, "", COND, "a1", 0, {"task_id": "t1"}))
    f = s.add(observation("NCC#N", "NCC#N", None, "scf_not_converged", "SCF not converged", {}, "a1", 0, {}))
    k = s.add(claim("Nitriles have a high ionization energy", "hypothesis", "a1", 0))
    b = s.add(fact("failure_boundary", "scf|nitrile", "Nitriles fail", {}))
    e = s.add(fact("feature_effect", "nitrile|increases", "Nitriles are high", {}))
    p = s.add(procedure("proc|scf|nitrile", "Avoid nitriles", "t", "a", "e", "l", "scf_not_converged", "nitrile"))
    s.link(k, r, "SUPPORTED_BY", "a1", "llm")
    s.link(e, k, "PROMOTED_FROM", ANALYST)
    s.link(b, f, "PROMOTED_FROM", ANALYST)
    s.link(p, e, "JUSTIFIED_BY", ANALYST, "llm")
    s.link(p, b, "DERIVED_FROM", ANALYST)
    return r, k, f, p


def test_edges_are_found_from_both_ends_and_filtered_by_type():
    s = store()
    r, k, f, p = chain(s)
    out = s.graph.outgoing(p)
    assert {e["type"] for e in out} == {"JUSTIFIED_BY", "DERIVED_FROM"}
    assert len(s.graph.incoming(k)) == 1 and s.graph.incoming(k)[0]["type"] == "PROMOTED_FROM"
    assert len(s.graph.outgoing(p, ["DERIVED_FROM"])) == 1
    both = {other for _, other in s.graph.neighbors(k, "both")}
    assert r in both and len(both) == 2
    e = s.graph.outgoing(k)[0]
    assert e["origin"] == "llm" and e["created_by"] == "a1" and e["created_at"] > 0 and e["id"].startswith("e:")


def test_multi_hop_traversal_is_bounded_and_keeps_the_path():
    s = store()
    r, k, f, p = chain(s)
    reach = {x.node: x for x in s.graph.dependents(r)}
    assert k in reach and p in reach and reach[p].depth == 3
    assert [e["type"] for e in reach[p].path] == ["SUPPORTED_BY", "PROMOTED_FROM", "JUSTIFIED_BY"]
    assert {x.node for x in s.graph.dependents(r, max_depth=1)} == {k}
    assert p in {x.node for x in s.graph.dependents(f)}
    assert len(s.graph.traverse(p, "both", None, 3, max_nodes=1)) == 1


def test_contradiction_and_association_are_not_dependencies():
    s = store()
    r, k, _, _ = chain(s)
    r2 = s.add(observation("CCC#N", "CCC#N", 8.0, None, "", COND, "a1", 0, {"task_id": "t2"}))
    v = s.add(judgment("verdict", "claim_check", k, "contradicted", "observation"))
    s.link(v, k, "JUDGES", ANALYST)
    s.link(v, r2, "CONTRADICTED_BY", ANALYST)
    s.link(r2, s.entity("CCC#N"), "ABOUT", CODE)
    assert s.graph.dependents(r2) == []                  # what contradicts a statement is not something it rests on
    assert {x.node for x in s.graph.dependents(r)} >= {k}


def test_duplicates_are_refused_and_origin_distinguishes_two_edges():
    s = store()
    r, k, _, _ = chain(s)
    eid, created = s.link(k, r, "SUPPORTED_BY", "a1", "llm")
    assert not created and eid == s.graph.find(k, "SUPPORTED_BY", r, "llm")["id"]
    _, created = s.link(k, r, "SUPPORTED_BY", "a1", "deterministic")      # the same relation, another origin
    assert created and len(s.graph.outgoing(k, ["SUPPORTED_BY"])) == 2


def test_missing_nodes_wrong_types_and_unknown_relations_are_refused():
    s = store()
    r, k, _, _ = chain(s)
    for args, exc in [((k, "obs:000000000000", "SUPPORTED_BY", "a1"), (KeyError, ValueError)),
                      ((r, k, "SUPPORTED_BY", CODE), ValueError),        # an observation does not rest on a claim
                      ((k, r, "LIKES", "a1"), ValueError),
                      ((k, r, "SUPPORTED_BY", "a1", "guess"), ValueError),
                      ((k, r, "CONTRADICTED_BY", "a2"), PermissionError)]:   # only the claim's author
        try:
            s.link(*args)
            raise AssertionError(f"accepted {args}")
        except exc:
            pass


def test_deletion_leaves_consistent_indexes():
    s = store()
    r, k, _, p = chain(s)
    e = s.graph.outgoing(k)[0]
    assert s.graph.remove(e["id"]) and not s.graph.remove(e["id"])
    assert s.graph.outgoing(k) == [] and all(x["source"] != k for x in s.graph.incoming(r))
    assert s.graph.find(k, "SUPPORTED_BY", r, "llm") is None and e["id"] not in {x["id"] for x in s.graph.all()}
    _, created = s.link(k, r, "SUPPORTED_BY", "a1", "llm")                  # can be created again
    assert created


def test_entity_nodes_carry_their_specific_features():
    s = store()
    node = s.entity("NC(=O)C(F)(F)F")
    motifs = {e["target"] for e in s.graph.outgoing(node, ["HAS_FEATURE"])}
    assert motifs == {"feat:trifluoromethyl", "feat:amide"}, motifs     # generic groups (carbonyl...) left out
    s.entity("NC(=O)C(F)(F)F")
    assert len(s.graph.outgoing(node)) == 2                                 # created once
    assert s.exists(node) and s.exists("feat:amide") and not s.exists("ent:CCO")


def test_nodes_hold_no_relations():
    s = store()
    r, k, f, p = chain(s)
    for i in (r, k, f, p):
        d = s.get(i).to_dict()
        assert not any(isinstance(v, str) and v.split(":")[0] in ("obs", "att", "clm", "jdg", "fact", "proc", "gd")
                       for v in d["data"].values()), d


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

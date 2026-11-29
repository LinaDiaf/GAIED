"""
The memory core knows no particular science: the same code runs with a non-chemical domain (tests/toy_domain.py,
alloys) and with the base domain (opaque identifiers, no features), without loading RDKit or the chemistry domain.
Redis required; scripted LLM.  python tests/test_generic_domain.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
os.environ["PGMEM_DOMAIN"] = "toy_domain"
os.environ["LLM_PROVIDER"] = "scripted"

from pgmem import retrieval  # noqa: E402
from pgmem.agent_client import MemoryClient  # noqa: E402
from pgmem.analyzer import Analyzer  # noqa: E402
from pgmem.config import Config  # noqa: E402
from pgmem.domain import DOMAIN  # noqa: E402
from pgmem.llm import EXPLAIN_FAILURES, EXTRACT_CLAIM, AnalysisLLM  # noqa: E402
from pgmem.store import MemoryStore  # noqa: E402

HOST, PORT = os.environ.get("REDIS_HOST", "localhost"), int(os.environ.get("REDIS_PORT", "6379"))
COND = {"model": "toy"}


def setup():
    cfg = Config(mode="full", namespace=f"test-generic-{time.time_ns()}", redis_host=HOST, redis_port=PORT,
                 campaign_id="c1", channels=("bm25", "graph"))
    store = MemoryStore.connect(HOST, PORT, cfg.namespace)
    return cfg, store, Analyzer(store, cfg, llm=AnalysisLLM("scripted"))


def drain(an):
    for _ in range(60):
        if not an.step(block_ms=10, retry_idle_ms=0):
            break


def alloy_memory():
    cfg, s, an = setup()
    a1 = MemoryClient(s, cfg, "a1")
    for x, v in (("Fe70Ni30", 310.0), ("Ni50Fe50", 290.0)):
        a1.record_result(x, v, COND, f"t-{x}", "w1", "c1")
    for x in ("Cr20Fe80", "Ni70Cr30"):
        a1.record_failure(x, "solver diverged", f"t-{x}", "w1", "c1")
    drain(an)
    return cfg, s, an, a1


def test_the_domain_is_plugged_in_without_chemistry():
    assert DOMAIN.name == "alloys" and Config.from_env().goal == "find alloys with a high yield strength"
    assert "rdkit" not in sys.modules and "domains.chemistry" not in sys.modules
    assert "alloy design workflow" in EXPLAIN_FAILURES and "<composition>" in EXTRACT_CLAIM
    assert "molecul" not in (EXPLAIN_FAILURES + EXTRACT_CLAIM).lower()


def test_entities_get_the_domain_identity_and_features():
    cfg, s, _, _ = alloy_memory()
    assert [e.key for e in s.by_key("M1", "Fe50Ni50")] == ["Fe50Ni50"]       # one spelling per entity
    feats = {e["target"] for e in s.graph.outgoing("ent:Cr20Fe80", ["HAS_FEATURE"])}
    assert feats == {"feat:cr", "feat:fe"}, feats


def test_recurring_failures_of_a_feature_give_a_procedure_and_guidance():
    cfg, s, _, _ = alloy_memory()
    procs = s.all("M4")
    assert [p.key for p in procs] == ["diverged|cr"] and s.features_of(procs[0].id) == ["cr"]
    msgs = [g.message for g in s.all_guidance()]
    assert any("alloys with the element cr" in m for m in msgs), msgs


def test_retrieval_and_applicability_work_through_the_graph():
    cfg, s, _, _ = alloy_memory()
    q = retrieval.build_query("Next: try Cr10Ni90")
    assert q.entities == ["Cr10Ni90"] and q.features == {"cr", "ni"}
    hits = retrieval.retrieve(s, "M2", q, 5, ("graph",), kinds=("failure",))
    assert {e.key for e, _, _ in hits} == {"Cr20Fe80", "Cr30Ni70"}
    assert [why for p in s.all("M4") if (why := retrieval.applicable(p, q, s))]


def test_statements_are_checked_in_the_domain_unit():
    cfg, s, an, a1 = alloy_memory()
    a1.record_conclusion("Results.\nKNOWLEDGE\n" + '[{"statement": "The yield strength of Fe70Ni30 is above 300", '
                         '"epistemic_status": "observation", "supporting": ["Fe70Ni30"]}]', "plan", None)
    drain(an)
    ver = [v for k, v in s.all_verifications().items() if k.startswith("m3:")]
    assert ver and ver[0]["verdict"] == "supported" and "MPa" in ver[0]["reason"], ver


BASE = """
import os, sys, time
sys.path[:0] = [%r]
os.environ.pop("PGMEM_DOMAIN", None)
from pgmem.agent_client import MemoryClient
from pgmem.config import Config
from pgmem.domain import DOMAIN
from pgmem import retrieval
from pgmem.store import MemoryStore
cfg = Config(mode="structured", namespace=f"test-base-{time.time_ns()}", redis_host=%r, redis_port=%d,
             channels=("bm25", "graph"))
s = MemoryStore.connect(cfg.redis_host, cfg.redis_port, cfg.namespace)
c = MemoryClient(s, cfg, "a1")
c.record_result("sample-17", 4.2, {}, "t1", "w1", "c1")
c.record_failure("sample-18", "crashed", "t2", "w1", "c1")
assert DOMAIN.name == "generic" and cfg.goal == ""
assert s.entities_of(s.all("M1")[0].id) == ["sample-17"] and not s.graph.outgoing("ent:sample-17", ["HAS_FEATURE"])
hits = retrieval.retrieve(s, "M1", retrieval.build_query("", ["sample-17"]), 5, cfg.channels)
assert [e.key for e, _, _ in hits] == ["sample-17"]
assert "rdkit" not in sys.modules and "domains.chemistry" not in sys.modules
print("base domain ok")
"""


def test_the_base_domain_runs_without_any_domain_module():
    env = {k: v for k, v in os.environ.items() if k != "PGMEM_DOMAIN"}
    out = subprocess.run([sys.executable, "-c", BASE % (ROOT, HOST, PORT)], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and "base domain ok" in out.stdout, out.stderr[-2000:]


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

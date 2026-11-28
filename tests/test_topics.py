"""
Tests of the topics of the shared memory (pgmem/topics.py): physical separation in Redis, one producer per topic
(checked by the code, and by Redis ACL users), facts never rewritten, one stream per topic and the analysis agent's
subscriptions. Scripted LLM, no xTB. Needs a Redis server >= 7 (ACL selectors): REDIS_HOST / REDIS_PORT (default
localhost:6379); the ACL test creates and deletes its own users. Run: python tests/test_topics.py
"""
from __future__ import annotations

import os
import secrets
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
os.environ["LLM_PROVIDER"] = "scripted"

import redis  # noqa: E402

from pgmem import acl  # noqa: E402
from pgmem.agent_client import MemoryClient  # noqa: E402
from pgmem.analyzer import Analyzer  # noqa: E402
from pgmem.config import Config  # noqa: E402
from pgmem.llm import AnalysisLLM  # noqa: E402
from pgmem.schema import Guidance, ProvRef, diagnosis, knowledge, result  # noqa: E402
from pgmem.store import MemoryStore  # noqa: E402
from pgmem.topics import ANALYZER_READS, ENTRY_TOPICS, TOPICS, topic_of_id  # noqa: E402

HOST, PORT = os.environ.get("REDIS_HOST", "localhost"), int(os.environ.get("REDIS_PORT", "6379"))
COND = {"method": "GFN2-xTB", "accuracy": 0.05, "fmax": 0.02, "max_steps": 250, "rdkit_seed": 1}
OK = {**COND, "converged": True}


def setup(**cfg_kw):
    cfg = Config(mode="full", namespace=f"test-topics-{time.time_ns()}", redis_host=HOST, redis_port=PORT,
                 campaign_id="c1", **cfg_kw)
    store = MemoryStore.connect(HOST, PORT, cfg.namespace)
    return cfg, store, Analyzer(store, cfg, llm=AnalysisLLM("scripted"))


def drain(an, rounds: int = 60):
    for _ in range(rounds):
        if not an.step(block_ms=10, retry_idle_ms=0):
            break


def keys(s: MemoryStore, family: str) -> set[str]:
    return set(s.r.scan_iter(s._k(family, "*")))


def raises(exc, fn, *a, **kw) -> bool:
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


# --------------------------------------------------------------------------------------------- tests
def test_each_kind_of_information_is_stored_in_its_own_topic():
    cfg, s, an = setup()
    a = MemoryClient(s, cfg, "CCO#a1")
    a.record_proposals(["CC#N", "NCC#N", "CCO"])
    a.record_result("CCO", 10.5, OK, "t1", "w1", "c1")
    a.record_failure("CC#N", "SCF not converged", "t2", "w1", "c1")
    a.record_failure("NCC#N", "SCF not converged", "t3", "w1", "c1")
    a.record_conclusion('Done.\nKNOWLEDGE\n[{"statement": "CCO has an ionization energy of 10.5 eV", '
                        '"epistemic_status": "observation", "supporting_molecules": ["CCO"]}]', "plan", None)
    drain(an)
    for topic in ("results", "failures", "attempts", "claims", "diagnoses"):
        entries = [k for k in keys(s, topic) if ":e:" in k]
        assert entries, f"nothing in {topic}"
        assert all(s.get(k.split(":e:")[1]).topic == topic for k in entries), topic
    # the layer M2 is read from three topics; a reader that needs one kind reads its topic only
    m2 = s.all("M2")
    assert {e.kind for e in m2} == {"failure", "attempt", "diagnosis"}
    assert {e.kind for e in s.all("failures")} == {"failure"} and len(s.all("failures")) == 2
    assert all(topic_of_id(e.id) == e.topic for e in m2)
    assert s.count("M2") == s.count("failures") + s.count("attempts") + s.count("diagnoses")
    # one key family per topic: no key of a topic holds another topic's entry
    assert not any(":failures:e:" in k for k in keys(s, "diagnoses"))
    assert s.topic_sizes()["results"] == 1 and s.topic_sizes()["verdicts"] >= 1


def test_only_the_topic_producer_can_write_it():
    cfg, s, _ = setup()
    r = result("CCO", "ionization_energy", 10.0, "eV", OK, "a1", ProvRef(task_id="t1"))
    assert raises(PermissionError, s.publish, r, "analyzer")
    assert raises(PermissionError, s.publish, diagnosis("x", "k", "text", "workflow", "observation", "a1"), "agent")
    assert raises(PermissionError, s.add_guidance, Guidance("do this", "workflow", "observation"), "agent")
    assert raises(PermissionError, s.set_verification, "m3:claims:x", {"verdict": "supported"}, "agent")
    assert raises(PermissionError, s.emit, "result", {"entry": "m1:results:x"}, "analyzer")
    assert raises(PermissionError, s.publish, knowledge("A statement", "hypothesis", "x"), "human")
    assert s.count("M1") == 0 and not s.all_guidance()
    assert {t: TOPICS[t].producer for t in ENTRY_TOPICS} == {
        "results": "agent", "failures": "agent", "attempts": "agent", "claims": "agent",
        "diagnoses": "analyzer", "procedures": "analyzer"}


def test_a_fact_is_written_once_and_never_rewritten():
    cfg, s, _ = setup()
    eid, merged = s.publish(result("CCO", "ionization_energy", 12.3, "eV", OK, "a1", ProvRef(task_id="t1")), "agent")
    body = s.r.get(s._k("results", "e", eid))
    again, merged = s.publish(result("CCO", "ionization_energy", 12.3, "eV", OK, "a2", ProvRef(task_id="t2")),
                              "agent")
    assert again == eid and merged
    assert s.r.get(s._k("results", "e", eid)) == body                 # the stored entry did not change
    e = s.get(eid)
    assert [p["task_id"] for p in e.prov_refs] == ["t1", "t2"] and e.history[0]["by"] == "a2"
    assert s.r.llen(s._k("results", "merges", eid)) == 1


def test_each_topic_has_its_stream_and_the_analysis_agent_reads_its_subscriptions_only():
    cfg, s, an = setup()
    a = MemoryClient(s, cfg, "CCO#a1")
    a.record_proposals(["CCO"])
    a.record_result("CCO", 10.5, OK, "t1", "w1", "c1")
    a.record_conclusion("Done.", "plan", None)
    drain(an)
    events = {t: {f["event"] for _, f in s.events((t,))} for t in TOPICS}
    assert events["results"] == {"result"} and events["attempts"] == {"proposals", "attempt"}
    assert "result" not in events["attempts"] and not events["campaign"]
    merged = s.events()
    assert [m[0] for m in merged] == sorted((m[0] for m in merged), key=lambda i: tuple(map(int, i.split("-"))))
    for t in TOPICS:                                    # consumer groups on the subscribed topics only
        try:
            groups = {g["name"] for g in s.r.xinfo_groups(s.log_key(t))}
        except redis.exceptions.ResponseError:
            groups = set()
        assert ("analyzer" in groups) == (t in ANALYZER_READS), t
        if t in ANALYZER_READS:
            g = next(x for x in s.r.xinfo_groups(s.log_key(t)) if x["name"] == "analyzer")
            assert g["pending"] == 0                    # everything read was processed and acknowledged


def test_a_delivery_is_the_agents_record_the_guidance_is_not_rewritten():
    cfg, s, _ = setup()
    gid = s.add_guidance(Guidance("Avoid nitriles", "technical_failure", "observation"), "analyzer")
    body = s.r.get(s._k("guidance", "e", gid))
    a = MemoryClient(s, cfg, "CCO#a1")
    assert "Avoid nitriles" in a.context("plan", "CCO")
    assert s.r.get(s._k("guidance", "e", gid)) == body
    g = s.get_guidance(gid)
    assert [d["agent"] for d in g.delivered] == ["CCO#a1"] and not s.pending_guidance("CCO#a1")
    assert any(f["event"] == "guidance_delivered" for _, f in s.events(("activity",)))


def test_redis_acl_users_enforce_the_separation():
    admin = redis.Redis(host=HOST, port=PORT, decode_responses=True)
    tag = secrets.token_hex(4)
    names = {p: f"pgmem-test-{tag}-{p}" for p in ("agent", "analyzer", "human")}
    pw = {p: secrets.token_hex(12) for p in names}
    acl.setup(admin, pw, names)
    try:
        cfg, s, _ = setup()
        ns = cfg.namespace
        as_ = {p: MemoryStore.connect(HOST, PORT, ns, names[p], pw[p]) for p in names}
        # the human sets the goal; the processes can read it, not change it
        as_["human"].update_goal("find molecules with high ionization energy")
        as_["agent"].set_goal("another goal")                  # refused by Redis, handled: nothing changes
        assert raises(redis.exceptions.NoPermissionError, as_["agent"].update_goal, "x")
        assert as_["analyzer"].goal() == "find molecules with high ionization energy"
        # the agents' code writes and announces results; the analysis agent, as its user, reads them through its
        # consumer groups and writes its diagnoses, guidance and verdicts
        a = MemoryClient(as_["agent"], cfg, "CCO#a1")
        a.record_proposals(["CC#N", "NCC#N"])
        a.record_failure("CC#N", "SCF not converged", "t2", "w1", "c1")
        a.record_failure("NCC#N", "SCF not converged", "t3", "w1", "c1")
        a.record_result("CCO", 10.5, OK, "t1", "w1", "c1")
        an = Analyzer(as_["analyzer"], cfg, llm=AnalysisLLM("scripted"))
        drain(an)
        assert as_["analyzer"].all("diagnoses") and as_["analyzer"].all_guidance()
        assert "Avoid" in a.context("plan", "CC#N")            # delivery written by the agent, as its user
        # Redis itself refuses a write outside the producer's topics, even by-passing the code's check
        r_an, r_ag = as_["analyzer"].r, as_["agent"].r
        assert raises(redis.exceptions.NoPermissionError, r_an.set, s._k("results", "e", "m1:results:fake"), "{}")
        assert raises(redis.exceptions.NoPermissionError, r_an.xadd, s.log_key("results"), {"event": "result"})
        assert raises(redis.exceptions.NoPermissionError, r_an.sadd, s._k("activity", "seen", "x"), "g")
        assert raises(redis.exceptions.NoPermissionError, r_ag.set, s._k("diagnoses", "e", "m2:diagnoses:x"), "{}")
        assert raises(redis.exceptions.NoPermissionError, r_ag.hset, s._k("verdicts", "records"), "k", "v")
        assert raises(redis.exceptions.NoPermissionError, r_ag.set, s._k("guidance", "e", "g:x"), "{}")
        assert raises(redis.exceptions.NoPermissionError, as_["human"].r.set, s._k("results", "e", "x"), "{}")
        assert as_["agent"].r.get(s._k("diagnoses", "e", as_["analyzer"].all("diagnoses")[0].id))   # reads all
        s.reset()
    finally:
        acl.remove(admin, names.values())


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

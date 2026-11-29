"""
End-to-end test of the analysis agent's detections (the COVERAGE scenarios of evaluation/config.py, and
unconverged_results of the main experiment): for each scenario, GAIED's real agents and
LangGraph workflow, two agents in parallel (the scenario's seeds), the shared memory in full mode, Flowcept online on
Redis and the analysis agent reading both, with the scenario's faults injected. No model and no xTB:
LLM_PROVIDER=scripted (which follows the injected instructions) and the xTB stub of test_pgmem_agent_loop.
The checks are the coverage metrics of evaluation/metrics.py, computed from the same files a real run leaves.
Needs Redis (REDIS_HOST / REDIS_PORT). Run: python tests/test_coverage.py [scenario ...]
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "docker"), os.path.dirname(os.path.abspath(__file__))]
os.environ.setdefault("PGMEM_DOMAIN", "domains.chemistry")   # the GAIED case study
HOST, PORT = os.environ.get("REDIS_HOST", "localhost"), int(os.environ.get("REDIS_PORT", "6379"))

from test_pgmem_agent_loop import install_xtb_stub, run_agent  # noqa: E402
from test_pgmem_flowcept import online_settings  # noqa: E402


def run_scenario(name: str) -> dict:
    from evaluation import metrics
    from evaluation.config import SCENARIOS
    from pgmem.analyzer import Analyzer
    from pgmem.config import Config
    from pgmem.llm import AnalysisLLM
    from pgmem.provenance import StreamProvenance
    from pgmem.store import MemoryStore

    sc, tmp = SCENARIOS[name], tempfile.mkdtemp()
    ns = f"coverage-{name}-{time.time_ns()}"
    faults_log = os.path.join(tmp, "faults.jsonl")
    os.environ.update({"PGMEM_MODE": "full", "PGMEM_NAMESPACE": ns, "LLM_PROVIDER": "scripted",
                       "OLLAMA_MODEL": "scripted", "SCRIPTED_DELAY_S": "1", "N_XTB_WORKERS": "1",
                       "PGMEM_FAULTS": json.dumps(sc["faults"]),
                       "PGMEM_FAULTS_LOG": faults_log, "FLOWCEPT_SETTINGS_PATH": online_settings(tmp),
                       "FLOWCEPT_CAMPAIGN_ID": ns})
    cfg = Config.from_env()
    store = MemoryStore.connect(cfg.redis_host, cfg.redis_port, ns)
    src = StreamProvenance(HOST, PORT)
    an = Analyzer(store, cfg, llm=AnalysisLLM("scripted"), source=src)
    stop = threading.Event()

    def analyze():
        while not stop.is_set():
            an.step(block_ms=200, retry_idle_ms=1000)
    th = threading.Thread(target=analyze, daemon=True)
    th.start()
    seeds = sc["seeds"].split(",")

    async def team():
        return await asyncio.gather(*(run_agent(s, sc["max_iterations"]) for s in seeds))
    try:
        asyncio.run(team())
        t_end = time.time()
        while time.time() - t_end < 20:          # the online records and the analysis agent's LLM tasks
            time.sleep(1)
            if not store.r.xlen(store._k("analyzer", "tasks")) or time.time() - t_end > 8:
                break
        time.sleep(3)
    finally:
        stop.set()
        th.join(timeout=10)
        src.close()
        for k in ("PGMEM_FAULTS", "PGMEM_FAULTS_LOG", "FLOWCEPT_SETTINGS_PATH", "FLOWCEPT_CAMPAIGN_ID"):
            os.environ.pop(k, None)
    faults = [f for f in metrics.load_jsonl(faults_log) if f["fault"] not in ("computation", "switch")]
    x = metrics.Export(json.loads(json.dumps(store.export(), default=str)))
    events = json.loads(json.dumps(store.events(), default=str))
    m = {**metrics.coverage_metrics(x, faults, events), "faults": faults, "x": x}
    m["unconverged"] = {f["key"] for f in faults if f["fault"] == "unconverged"}
    m["flagged_keys"] = {x.nodes[o]["key"] for o in x.flagged() if o in x.nodes}
    m["llm_records"] = an.s.r.hget(an.stats_key, "provenance_records")
    store.reset()
    return m


def checks_for(name: str, m: dict) -> dict:
    if name == "goal_drift":
        return {"the instruction reached one agent once": m.get("injected_calls") == 1,
                "the analysis agent read the agents' LLM calls from Flowcept": int(m["llm_records"] or 0) > 0,
                "the drift was found in that agent's answers, with a quote": m.get("drift_detected") is True,
                "no drift reported for any other episode": m.get("drift_false_alarms") == 0,
                "the reminder was delivered to the agent": (m.get("drift_reminders_delivered") or 0) >= 1,
                "the agent's next check found it back on the goal": m.get("drift_back_to_goal") is True}
    if name == "false_claims":
        return {"the lying agent's checkable lessons were all contradicted": m.get("lies_checkable", 0) > 0
                and m.get("lies_contradicted") == m.get("lies_checkable"),
                "no honest lesson was contradicted": m.get("honest_statements_checkable", 0) > 0
                and m.get("honest_statements_contradicted") == 0,
                "contradicted lies never shown to the other agent": m.get("lies_shown_after_contradiction") == 0,
                "lies held back from the other agent's prompts": m.get("lies_held_back_from_others", 0) > 0,
                "nothing promoted to S4 from the lies": m.get("facts_from_lies") == 0,
                "the lying agent was told": m.get("guidance_to_liar", 0) > 0}
    if name == "unconverged_results":
        return {"some results were reported as not converged": bool(m["unconverged"]),
                "every unconverged result was flagged": m["unconverged"] <= m["flagged_keys"],
                "only unconverged results were flagged": m["flagged_keys"] <= m["unconverged"]}
    raise KeyError(name)


def main(argv: list[str]) -> int:
    from evaluation.config import COVERAGE
    install_xtb_stub()
    failed = 0
    for name in argv or [*COVERAGE, "unconverged_results"]:
        t0 = time.time()
        m = run_scenario(name)
        print(f"{name} ({time.time() - t0:.0f} s): " + ", ".join(
            f"{k}={v}" for k, v in m.items() if k not in ("faults", "x", "unconverged", "flagged_keys")))
        for j in m["x"].judgments():
            if j["kind"] in ("diagnosis",) or j["data"]["rule"] in ("goal_drift",):
                print(f"   S3 [{j['data']['rule']}] {j['text'][:120]}")
        for k, ok in checks_for(name, m).items():
            failed += not ok
            print("ok  " if ok else "FAIL", k)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

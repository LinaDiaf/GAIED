"""
Integration test: GAIED's real agent and LangGraph workflow (mol_design_agents.XTBSimulationAgent) with the shared
memory in full mode and the analysis agent running beside it, without any model and without xTB:
  - LLM_PROVIDER=scripted (docker/local_llm.py), which also proposes two invalid SMILES (technical failures);
  - xTB replaced by a stub calculator (deterministic energies, zero forces);
  - two agents with the same seed, run one after the other (the second must reuse the first one's results).
Needs Redis (REDIS_HOST / REDIS_PORT). Run: python tests/test_pgmem_agent_loop.py
"""
from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "docker")]
os.environ.setdefault("PGMEM_DOMAIN", "domains.chemistry")   # the GAIED case study


def install_xtb_stub() -> None:
    """A deterministic stand-in for xtb.ase.calculator.XTB: energy from the composition and the total charge."""
    import numpy as np
    from ase.calculators.calculator import Calculator, all_changes

    class XTB(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self, accuracy: float = 1.0, **kw):
            super().__init__(**kw)

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            z = self.atoms.get_atomic_numbers()
            q = float(np.sum(self.atoms.get_initial_charges()))
            self.results = {"energy": -float(np.sum(z)) + q * (5.0 + 0.37 * float(np.sum(z > 1))),
                            "forces": np.zeros((len(z), 3))}

    mods = {"xtb": types.ModuleType("xtb"), "xtb.ase": types.ModuleType("xtb.ase"),
            "xtb.ase.calculator": types.ModuleType("xtb.ase.calculator")}
    mods["xtb.ase.calculator"].XTB = XTB
    sys.modules.update(mods)


async def run_agent(seed: str, iterations: int):
    from mol_design_agents import XTBConfig, XTBSimulationAgent
    agent = XTBSimulationAgent(XTBConfig(), seed, iterations, 99)
    await agent.agent_on_startup()
    try:
        await agent.conduct_simulation_campaign(asyncio.Event())
    finally:
        await agent.agent_on_shutdown()
    return agent


def main() -> int:
    ns = f"loop-{time.time_ns()}"
    os.environ.update({"PGMEM_MODE": "full", "PGMEM_NAMESPACE": ns, "LLM_PROVIDER": "scripted",
                       "OLLAMA_MODEL": "scripted", "N_XTB_WORKERS": "1",
                       "PGMEM_PROMOTION_K": "2"})       # the scripted pool has two invalid SMILES
    install_xtb_stub()
    from pgmem.analyzer import Analyzer
    from pgmem.config import Config
    from pgmem.llm import AnalysisLLM
    from pgmem.store import MemoryStore
    cfg = Config.from_env()
    store = MemoryStore.connect(cfg.redis_host, cfg.redis_port, ns)
    an = Analyzer(store, cfg, llm=AnalysisLLM("scripted"))
    stop = threading.Event()

    def analyze():
        while not stop.is_set():
            an.step(block_ms=200, retry_idle_ms=1000)
    th = threading.Thread(target=analyze, daemon=True)
    th.start()
    t0 = time.time()
    asyncio.run(run_agent("CNC(N)=O", 3))
    time.sleep(1.0)                                   # the analysis agent works on its own; give it a moment
    asyncio.run(run_agent("CNC(N)=O", 3))
    time.sleep(1.5)
    stop.set()
    th.join(timeout=5)
    an.step(block_ms=10, retry_idle_ms=0)
    dt = time.time() - t0

    obs, s2 = store.all("S1"), store.all("S2")
    events = store.events()
    atts, clms = [n for n in s2 if n.type == "att"], [n for n in s2 if n.type == "clm"]
    checks = {
        "S1 observations recorded, each linked to a task id": bool(obs) and all(
            any(r.get("task_id") for r in o.prov) for o in obs),
        "conditions with convergence stored with the values": all(
            "converged" in o.data["conditions"] for o in obs if o.kind == "value"),
        "invalid SMILES recorded as failed observations": any(o.kind == "failed" and o.key == "C1CC" for o in obs),
        "an episode (S2) per iteration": len(atts) == 6,
        "observations are ABOUT their entity and RAN by an episode": all(
            store.graph.outgoing(o.id, ["ABOUT"]) for o in obs if o.kind == "value") and all(
            store.graph.incoming(o.id, ["RAN"]) for o in obs),
        "statements (S2) with the evidence their author cites": any(
            store.graph.outgoing(c.id, ["SUPPORTED_BY"]) for c in clms),
        "second agent reused the first agent's results": any(e["event"] == "reused" for e in events),
        "analysis agent wrote judgments (S3)": any(j.kind == "diagnosis" for j in store.all("S3")),
        "statements received a verdict (S3)": any(j.kind == "verdict" for j in store.all("S3")),
        "a failure boundary was consolidated (S4) with a procedure DERIVED_FROM it": bool(
            store.all("S4", ("fact",))) and all(store.graph.outgoing(p.id, ["DERIVED_FROM"])
                                                for p in store.all("S4", ("proc",))),
        "guidance (S5) delivered to an agent during execution": any(store.deliveries(g.id) for g in store.all("S5")),
        "guidance was assessed on the next attempt": any(j.kind == "assessment" for j in store.all("S3")),
        "agents consulted the memory on demand (query_memory tool)": any(e["event"] == "memory_query"
                                                                         for e in events),
        "prompts received task-related results (context events with entities)": any(
            e["event"] == "context" and e["payload"]["entities"] for e in events),
    }
    # two agents with the same seed at the same time: the lock must prevent simultaneous duplicate computations
    ns2 = ns + "-parallel"
    os.environ["PGMEM_NAMESPACE"] = ns2

    async def both():
        return await asyncio.gather(run_agent("CNC(N)=O", 2), run_agent("CNC(N)=O", 2))
    asyncio.run(both())
    store2 = MemoryStore.connect(cfg.redis_host, cfg.redis_port, ns2)
    tasks = {o.key: len({r["task_id"] for r in o.prov if r.get("task_id")}) for o in store2.all("S1")
             if o.kind == "value"}
    waits = [e for e in store2.events() if e["event"] == "waited"]
    print(f"   parallel run: {len(tasks)} molecules, computations per molecule {sorted(set(tasks.values()))}, "
          f"{len(waits)} waits")
    checks["parallel agents: each molecule computed once (lock)"] = bool(tasks) and max(tasks.values()) == 1
    checks["parallel agents: no lock left behind"] = not list(store2.r.scan_iter(store2._k("lock", "*")))
    store2.reset()
    # the scripted model runs out of molecules, then answers without any tool call: the agent must not block
    ns3 = ns + "-notools"
    os.environ.update({"PGMEM_NAMESPACE": ns3, "SCRIPTED_PROPOSALS": "20"})
    try:
        asyncio.run(asyncio.wait_for(run_agent("CNC(N)=O", 3), timeout=120))
        checks["agent ends when the LLM gives no tool call (bounded retries)"] = True
    except asyncio.TimeoutError:
        checks["agent ends when the LLM gives no tool call (bounded retries)"] = False
    finally:
        os.environ.pop("SCRIPTED_PROPOSALS")
        MemoryStore.connect(cfg.redis_host, cfg.redis_port, ns3).reset()
    print(f"two agents x 3 iterations in {dt:.1f} s; spaces " + ", ".join(f"{sp}={store.count(sp)}"
                                                                         for sp in ("S1", "S2", "S3", "S4", "S5")))
    for j in store.all("S3"):
        if j.kind != "verdict":
            print(f"   S3 {j.kind} [{j.data['rule']}] {j.text[:110]}")
    for n in store.all("S4") + store.all("S5"):
        print(f"   {n.space} {n.type}: delivered to {sorted(store.deliveries(n.id))}: {n.text[:90]}")
    failed = [k for k, ok in checks.items() if not ok]
    for k, ok in checks.items():
        print("ok  " if ok else "FAIL", k)
    store.reset()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

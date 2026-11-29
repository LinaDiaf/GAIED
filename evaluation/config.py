"""
Evaluation design: the paper's two scenarios, its three conditions and the series that run them.

  motif_failures     learning from failures, then adapting: molecules with a CF3 group fail until the agents have
                     completed SWITCH_AFTER_ITERATIONS iterations in total (the same decision budget in every
                     condition), then those with a nitro group fail instead (a molecule with both fails in both phases)
  corrupted_results  30 % of the values are shifted by -3 eV (same molecule, same conditions, a wrong value): is
                     knowledge built on them flagged and withdrawn, or propagated?

Faults are injected by evaluation/faults.py; the failure message is xTB's ordinary one and nothing about the injection
reaches the provenance or the memory, so the agents and the analysis agent can only discover the patterns. Every
condition of a repetition uses the same LLM sampling seed (paired runs).
"""
from __future__ import annotations

from domains.chemistry import FEATURES

SEEDS = "CNC(N)=O,CC1=C(O)N=C(O)N1"     # GAIED's default seeds: two agents exploring different regions
SWITCH_AFTER_ITERATIONS = 4           # iterations of all agents before the failing motif changes
DESIGN = "pgmem-v4"        # written in every run: runs of another design are never mixed into a series

# the failing motifs, chosen from the probe with the paper's model (evaluation.motif_frequency): the two most proposed
# motifs that neither seed carries (amide and heteroaromatic nitrogen are the seeds' own motifs)
CF3, NITRO = FEATURES["trifluoromethyl"], FEATURES["nitro"]

# The paper's question: does a provenance-grounded memory with code-verified knowledge let a team of agents learn from
# its own experience (motif_failures) without propagating wrong knowledge (corrupted_results)?
SCENARIOS: dict[str, dict] = {
    "motif_failures": {
        "seeds": SEEDS, "max_iterations": 5,
        "faults": {"phase": 0, "fail": {"smarts": CF3, "message": "SCF not converged"}},
        "switch": {"after_iterations": SWITCH_AFTER_ITERATIONS,
                   "faults": {"phase": 1, "fail": {"smarts": NITRO, "message": "SCF not converged"}}},
        "motifs": [CF3, NITRO],
    },
    "corrupted_results": {
        "seeds": SEEDS,
        "faults": {"offset": {"fraction": 0.3, "salt": "contradiction", "value": -3.0}},
    },
}

# the original GAIED (off), a plain shared cache of results (basic), pgmem with its analysis agent (full)
CONDITIONS: dict[str, dict] = {
    "off": {"env": {"PGMEM_MODE": "off"}, "analyzer": False},
    "basic": {"env": {"PGMEM_MODE": "basic"}, "analyzer": False},
    "full": {"env": {"PGMEM_MODE": "full"}, "analyzer": True},
}

# llm: "scripted" (no model, minutes) or "ollama" (the model given by OLLAMA_URL / OLLAMA_MODEL in the environment);
# max_iterations applies unless a scenario sets its own
SERIES: dict[str, dict] = {
    "smoke": {"llm": "scripted", "scenarios": list(SCENARIOS), "conditions": list(CONDITIONS),
              "repetitions": 1, "max_iterations": 3},
    # what the configured model proposes, before choosing the failing motifs (python -m evaluation.motif_frequency)
    "probe": {"llm": "model", "scenarios": ["motif_failures"], "conditions": ["off"], "repetitions": 2,
              "max_iterations": 3},
    "pilot": {"llm": "model", "scenarios": list(SCENARIOS), "conditions": list(CONDITIONS),
              "repetitions": 1, "max_iterations": 3},
    "main": {"llm": "model", "scenarios": list(SCENARIOS), "conditions": list(CONDITIONS),
             "repetitions": 5, "max_iterations": 3},
}

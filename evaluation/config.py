"""
Evaluation design: scenarios, conditions and series (which runs to execute).

Four controlled scenarios cover the specification's situations (inefficient exploration and redundant computations
are measured in every run):

  motif_failures          repeated technical failures, then a change of context: molecules with a CF3 group
                          fail until the agents have completed SWITCH_AFTER_ITERATIONS iterations in total (the same
                          decision budget in every condition), then those with a nitro group fail instead (a molecule
                          with both fails in both phases). Learning from failures, procedures for a motif, and a
                          procedure that becomes ineffective.
  invalid_artifacts       30 % of the optimizations are cut after 3 steps (not converged); what rests on them
  corrupted_results       30 % of the values are shifted by -3 eV (same molecule, same conditions, a wrong value).
                          With a memory a molecule is computed once, so no second measurement contradicts the wrong
                          one: this tests the maintenance of knowledge built on corrupted results
  redundant_computations  two agents start from the same molecule

Faults are injected by evaluation/faults.py; the failure message is xTB's ordinary one and nothing about the injection
reaches the provenance or the memory, so the agents and the analysis agent can only discover the patterns.

Conditions: the specification's four (off, basic, structured, full) and ablations of full: each retrieval channel,
on-demand access, the depth of the analysis agent's graph traversal, and each of its two sources. Every condition of
a repetition uses the same LLM sampling seed (paired runs).
"""
from __future__ import annotations

from domains.chemistry import FEATURES

DIFFERENT_SEEDS = "CNC(N)=O,CC1=C(O)N=C(O)N1"     # GAIED's default seeds: two agents exploring different regions
SAME_SEEDS = "CNC(N)=O,CNC(N)=O"                  # two agents starting from the same molecule
SWITCH_AFTER_ITERATIONS = 4                       # iterations of all agents before the failing motif changes
DESIGN = "pgmem-v4"        # written in every run: runs of another design are never mixed into a series

# the failing motifs, chosen from the probe with the paper's model (evaluation.motif_frequency): the two most proposed
# motifs that neither seed carries (amide and heteroaromatic nitrogen are the seeds' own motifs)
CF3, NITRO = FEATURES["trifluoromethyl"], FEATURES["nitro"]

SCENARIOS: dict[str, dict] = {
    "motif_failures": {
        "seeds": DIFFERENT_SEEDS, "max_iterations": 5,
        "faults": {"phase": 0, "fail": {"smarts": CF3, "message": "SCF not converged"}},
        "switch": {"after_iterations": SWITCH_AFTER_ITERATIONS,
                   "faults": {"phase": 1, "fail": {"smarts": NITRO, "message": "SCF not converged"}}},
        "motifs": [CF3, NITRO],
    },
    "invalid_artifacts": {
        "seeds": DIFFERENT_SEEDS,
        "faults": {"truncate": {"fraction": 0.3, "salt": "artifacts", "steps": 3}},
    },
    "corrupted_results": {
        "seeds": DIFFERENT_SEEDS,
        "faults": {"offset": {"fraction": 0.3, "salt": "contradiction", "value": -3.0}},
    },
    "redundant_computations": {"seeds": SAME_SEEDS, "faults": {}},
}

CONDITIONS: dict[str, dict] = {
    # what each condition changes (docs/EVALUATION.md)
    "off": {"env": {"PGMEM_MODE": "off"}, "analyzer": False},
    "basic": {"env": {"PGMEM_MODE": "basic"}, "analyzer": False},
    "structured": {"env": {"PGMEM_MODE": "structured"}, "analyzer": False},
    "full": {"env": {"PGMEM_MODE": "full"}, "analyzer": True},
    # ablations of full
    "full-no-graph": {"env": {"PGMEM_MODE": "full", "PGMEM_CHANNELS": "bm25,semantic"}, "analyzer": True},
    "full-no-semantic": {"env": {"PGMEM_MODE": "full", "PGMEM_CHANNELS": "bm25,graph"}, "analyzer": True},
    "full-scheduled-only": {"env": {"PGMEM_MODE": "full", "PGMEM_ON_DEMAND": "false"}, "analyzer": True},
    "full-no-consolidation": {"env": {"PGMEM_MODE": "full", "PGMEM_CONSOLIDATION": "false"}, "analyzer": True},
    "full-no-routing": {"env": {"PGMEM_MODE": "full", "PGMEM_ROUTING": "false"}, "analyzer": True},
    "full-direct-impact": {"env": {"PGMEM_MODE": "full", "PGMEM_ANALYSIS_DEPTH": "1"}, "analyzer": True},
    "full-memory-only": {"env": {"PGMEM_MODE": "full", "PGMEM_ANALYSIS_SOURCES": "memory"}, "analyzer": True},
    "full-provenance-only": {"env": {"PGMEM_MODE": "full", "PGMEM_ANALYSIS_SOURCES": "provenance"}, "analyzer": True},
}

# The paper's question: does a provenance-grounded memory with code-verified knowledge let a team of agents learn from
# its own experience (motif_failures) without propagating wrong knowledge (corrupted_results)? Compared with the
# original GAIED (off) and with a plain shared cache of results (basic).
PAPER_SCENARIOS = ["motif_failures", "corrupted_results"]
MAIN_CONDITIONS = ["off", "basic", "full"]
ABLATIONS = [c for c in CONDITIONS if c not in MAIN_CONDITIONS]     # kept for reviewers' questions, not run

# llm: "scripted" (no model, minutes) or "ollama" (the model given by OLLAMA_URL / OLLAMA_MODEL in the environment);
# max_iterations applies unless a scenario sets its own
SERIES: dict[str, dict] = {
    "smoke": {"llm": "scripted", "scenarios": list(SCENARIOS), "conditions": MAIN_CONDITIONS + ABLATIONS,
              "repetitions": 1, "max_iterations": 3},
    # what the configured model proposes, before choosing the failing motifs (python -m evaluation.motif_frequency)
    "probe": {"llm": "model", "scenarios": ["motif_failures"], "conditions": ["off"], "repetitions": 2,
              "max_iterations": 3},
    "pilot": {"llm": "model", "scenarios": PAPER_SCENARIOS, "conditions": MAIN_CONDITIONS,
              "repetitions": 1, "max_iterations": 3},
    "main": {"llm": "model", "scenarios": PAPER_SCENARIOS, "conditions": MAIN_CONDITIONS,
             "repetitions": 5, "max_iterations": 3},
    "ablations": {"llm": "model", "scenarios": list(SCENARIOS), "conditions": ABLATIONS,
                  "repetitions": 2, "max_iterations": 3},
}

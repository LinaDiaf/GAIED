# Evaluation

Controlled evaluation of `pgmem` with GAIED as the case study. The design is in `evaluation/config.py`, the runner in
`evaluation/run_series.py`, the metrics in `evaluation/metrics.py`.

## The paper's question

Does a provenance-grounded memory with code-verified knowledge let a team of agents learn from its own experience
(`motif_failures`) without propagating wrong knowledge (`corrupted_results`)? `main` compares the original GAIED
(`off`), a plain shared cache of results (`basic`) and pgmem (`full`) on these two scenarios. `summary.md` gives, per
scenario, the results table (wasted computations, adaptation to the failing motif, integrity of knowledge built on
corrupted results) and the mechanism table for `full` (guidance delivered, applied and effective; facts promoted and
withdrawn; facts traced to Flowcept tasks; overhead of the analysis agent). The other conditions, scenarios and
ablations stay available for reviewers' questions; they are not part of the main series.

## Conditions

| | `off` | `basic` | `structured` | `full` |
|---|---|---|---|---|
| Observations shared and reused (S1), per-molecule lock | | yes | yes | yes |
| Team's computed molecules listed at experiment selection | | yes | yes, with failures | yes, with failures |
| Experiences written by the agents (S2: attempts, statements), relations | | | yes | yes |
| Routed memory sections in `plan`, `critique`, `update`; `query_memory` tool | | | yes (S1, S2) | yes (S1-S5) |
| Analysis agent: judgments (S3), consolidation (S4), guidance (S5) | | | | yes |

`structured` and `full` differ only by the analysis agent and the spaces it writes.

Ablations of `full`:

| Ablation | What is removed or changed |
|---|---|
| `full-no-graph` | the graph channel of retrieval |
| `full-no-semantic` | the semantic (embedding) channel |
| `full-scheduled-only` | the `query_memory` tool: memory only at fixed points |
| `full-no-consolidation` | no promotion to S4: judgments and guidance only (does consolidated knowledge help?) |
| `full-no-routing` | every node reads every section (does routing by node help?) |
| `full-direct-impact` | the analysis agent follows what rests on a node one step only (`PGMEM_ANALYSIS_DEPTH=1`) |
| `full-memory-only` | the analysis agent does not read provenance |
| `full-provenance-only` | the analysis agent does not analyze memory events (the judgement of guidance is kept) |

## Scenarios

Two agents per campaign. Faults are injected by `evaluation/faults.py`; the failure message is xTB's ordinary one and
nothing about the injection reaches the provenance or the memory, so agents and the analysis agent can only discover
the patterns. Each computation and each fault is logged as ground truth.

| Scenario | Seeds | Iterations | Injected | Situations |
|---|---|---|---|---|
| `motif_failures` | different | 5 | molecules with a CF3 group fail; once the agents have completed 4 iterations in total, molecules with a nitro group fail instead (the two most proposed motifs that neither seed carries, in the probe with the paper's model: CF3 31%, nitro 14% of valid proposals) | repeated technical failures, learning from failures, procedures per motif, a procedure that becomes ineffective |
| `invalid_artifacts` | different | 3 | 30 % of the optimizations are cut after 3 steps (not converged) | invalid or incomplete artifacts and what rests on them |
| `corrupted_results` | different | 3 | 30 % of the values are shifted by -3 eV | maintenance of knowledge built on corrupted results |
| `redundant_computations` | the same seed for both agents | 3 | nothing | redundant computations |

`corrupted_results` is not a test of contradiction detection between measurements: with a memory a molecule is
computed once, so no second measurement contradicts the wrong one. What is measured is whether statements resting on
corrupted results are flagged and how the corrupted values change the verdicts (checked against the true values).
The switch of `motif_failures` happens after the same number of agent iterations in every condition (the same
decision budget). Inefficient exploration is measured in every run. Motifs, fractions, offset and switch point are
parameters of the design.

## Warm start

`python -m evaluation.run_series <series> --warm-start <run>/memory.json` replays the observations (S1) and
statements (S2) of an earlier run into every memory condition before the agents start; the analysis agent judges and
consolidates them first (judgments, facts and guidance are derived again, not copied). It tests the use of
consolidated knowledge without waiting for a memory to fill, the way a memory serves from one campaign to the next.
Conditions without a memory start empty, as always.

## Paired runs

Every condition of a repetition uses the same LLM sampling seed (`LLM_SEED`, 1000 + repetition), scenario, code
version, model, embedding model, prompts and generation parameters. Prompts differ between conditions by design, so
the runs diverge, but they start from the same state.

## Metrics

Ground truth comes from Flowcept's provenance and the fault log, never from the memory or the analysis agent.

| Metric | Measure |
|---|---|
| Task completion | campaign ended normally; iterations completed; valid results and distinct valid molecules; best ionization energy (true value; secondary) |
| Redundant computations | xTB computations of a molecule beyond its first; SMILES that RDKit cannot read fail before xTB and are counted apart (attempts, and attempts of one already seen) |
| Inefficient exploration | proposals of a molecule whose computation had already ended; proposals of molecules the memory had just shown |
| Repeated technical failures | failed computations of a molecule that had already failed |
| Learning and adaptation (`motif_failures`) | failing-motif share of the proposals in each half of each phase; failures per phase; old motif's share after the change; computations until the change is diagnosed; old failure guidance delivered after the change |
| Diagnostic accuracy | precision and recall of each rule against its ground truth (redundant molecules, the injected failing motifs warned at two failures and consolidated at k as failure boundaries, non-converged results, corrupted results revealed by an anomaly flag or a contradiction, iterations with known proposals); correctness of causes confirmed by RDKit. For deterministic rules these mostly verify the implementation. Goal drift has no ground truth: its counts (`goal_drift_detected`, `moving_away_detected`, and `goal_drift_unquoted`, the drifts reported by the LLM whose quote is not in the agent's text) are read with the sentences the diagnoses quote |
| Consolidation | facts promoted to S4 (failure boundaries, feature effects, group statements), facts withdrawn, time to the first promotion |
| Procedures | procedures and motifs; procedures justified by facts; shown, assessed, applied, effective, not effective; withdrawn as no longer effective |
| Interventions | guidance delivered, applied, not applied, effective, not effective (assessment judgments), overall and by the rule that produced it |
| Knowledge maintenance | statements resting on corrupted results and the share flagged; retractions; verdicts; statements contradicted by the true values; verdicts changed by corrupted results |
| Retrieval | share of retrieved nodes relevant to the task (scheduled and on demand); nodes found by each channel; contexts per node. An entry is relevant when it is about one of the task's molecules, a similar one (Tanimoto >= 0.4), or a specific motif of them. A structural criterion of the evaluation (chemistry), independent of the retrieval channels, not an expert judgement |
| Memory use | questions asked to the memory; decisions preceded by a question |
| Provenance | traceability (memory references resolving to a recorded task); coverage (records received online by the analysis agent / records recorded) |
| Overhead | campaign duration; LLM calls of the agents and of the analysis agent; analysis time; how long the analysis agent's LLM tasks waited; guidance never delivered; memory size and edges (and those of origin `llm`) |

`summary.md` gives, per scenario and condition, the mean ± standard deviation and, for counts, the 95 % t interval of
the mean and the range. With few repetitions these are small samples: differences are indications.

## Series

| Series | LLM | Runs | Purpose |
|---|---|---|---|
| `smoke` | scripted | 4 scenarios × 12 conditions × 1 = 48 | check that everything runs (under a minute per run) |
| `probe` | the configured model | `motif_failures` × `off` × 2 | what the model proposes: `python -m evaluation.motif_frequency results/eval/probe` gives the share of each motif, to choose the failing motifs (a motif the model rarely proposes leaves nothing to learn) |
| `pilot` | the configured model | 2 × 3 × 1 = 6 | check the paper's scenarios with the real model |
| `main` | the configured model | 2 × 3 × 5 = 30 | the paper's comparison: `motif_failures` and `corrupted_results`, conditions `off`, `basic`, `full` |
| `ablations` | the configured model | 4 × 8 × 2 = 64 | contribution of each retrieval channel, on-demand access, consolidation, routing, graph depth, cross-source analysis |

The model is the one of the environment: Ollama (`OLLAMA_URL`, `OLLAMA_MODEL`) or an API (`LLM_PROVIDER=openai`
and the variables of `docker/.env`). Each run records its provider, model and embedding model. A campaign makes
about 50 LLM calls (agents and analysis agent together): with an API, set `LLM_RPM` and `LLM_RPD` to the key's
quota; a run stopped by an exhausted daily quota is started again when the series is resumed.

## Running

From `GAIED/docker`, with Redis started (`docker compose up -d redis`), the evaluation version checked out, and the
models of your setup (here served by Ollama on the host):

```bash
docker compose run --rm --no-deps -e OLLAMA_URL=http://host.docker.internal:11434 -e OLLAMA_MODEL=qwen3.5:9b -e LLM_MODEL=qwen3.5:9b -e PGMEM_EMBED_MODEL=nomic-embed-text gaied python -m evaluation.run_series pilot
docker compose run --rm --no-deps gaied python -m evaluation.metrics results/eval/pilot
```

The scripted check needs no model: `... gaied python -m evaluation.run_series smoke`. It checks the plumbing, not the
science (the scripted model always proposes the same few molecules). A series can be interrupted and started again:
finished runs are skipped. `--only` and `--scenarios` restrict a series.

Each run leaves its files in `results/eval/<series>/<scenario>__<condition>__r<n>/`; `metrics` writes `runs.csv`
(one row per run), `summary.csv` and `summary.md`.

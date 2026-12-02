# Development campaigns

Campaigns run during development, on earlier versions of `pgmem` (Qwen 3.5 9B through Ollama, real xTB,
two agents, three iterations). The code changed between them, so they are not part of the evaluation. Each
observation is classified as handled automatically by the existing rules, not covered (a general problem type), or a
bug that was fixed.

| Campaign | Handled automatically | Not covered | Bug fixed |
|---|---|---|---|
| real1 (two seeds; cut short by the stop rule) | guidance delivered; an agent ignored "do not propose these invalid SMILES again", recorded as not applied; M3 filled by the agents with kinds and statuses | | proposals compared with the memory too late (false "already measured"); list-typed procedure fields |
| real2 (cut short) | genuine repeated proposals detected; invalid-SMILES failures diagnosed; a wrong LLM explanation kept as `candidate_explanation`; M4 procedure derived from two experiences | the same failure diagnosed twice (memory and provenance) | formatting of procedure actions |
| real3 (complete) | reuse of another agent's result; full guidance cycle (6 applied, 5 effective, 1 not effective); contradicting evidence added without overwriting; triple computation detected; repeated proposals stopped after targeted guidance | simultaneous duplicate computations (lock added); effectiveness judged once and agent-declared epistemic status (documented limitations) | evidence of knowledge about a failed molecule; misleading task-error text; guidance counting units; unusable LLM answers not logged; "applied" test unsuited to invalid-SMILES guidance (RDKit test); procedure never drafted again after an unusable LLM answer |
| lock1 (same seed twice; namespace reused) | iterations without a tool call end instead of blocking the agent; invalid-SMILES guidance judged by RDKit; M4 procedure created | a molecule whose failure is confirmed can be proposed and computed again in a later iteration (documented limitation) | an agent blocked for 12 minutes (unbounded tool-call retries in the original loop); an iteration without proposals counted as applied guidance; M4 status counting deliveries as applications |
| lock2 (same seed twice) | one computation for a molecule proposed by both agents at once; guidance not applied, then applied and effective; no procedure without repeated failures | evidence cited by an agent for a wrong statement (documented limitation) | |
| pilot (first evaluation design: 6 scenarios × 4 conditions × 1, Qwen 3.5 9B) | no successful computation repeated with a memory (all remaining duplicates are failed molecules computed again); 10 of 10 statements resting on non-converged results flagged by the analysis agent (0 of 6 without it); every non-converged result diagnosed | no contradiction detected (recall 0); random failures leave no pattern to learn, so the ineffective-procedure scenario never triggered; re-proposals frequent (26 to 42 %) | scenario design: failures by chemical motif with a switch at a fixed number of iterations; retrieval was not task-aware; M2 kinds filtered after ranking; M1 deduplication split by SMILES spelling; injected failure message revealed the injection |

These observations shaped the current design (`docs/PGMEM.md`) and evaluation (`docs/EVALUATION.md`).

Operational issues, unrelated to the system: Ollama stopped (real2, first try); a too short stop rule given in the
commands (real1, real2).

## Pilots of pgmem v3 (evaluation design pgmem-v3.1)

**Pilot with Qwen 3.5 9B** (16 runs, results folder `pilot_qwen9b_v3`): the analysis agent could not keep pace
(most guidance created after the end: 1 to 5 delivered of 11 to 21); 37 % of the proposals were invalid SMILES;
nitrile 12 % and CF3 10 % of valid proposals. Led to: LLM tasks queued behind the rules, JSON answers with line
breaks accepted, goal kept in the memory, change of model.

**Model choice** (remote PC: RX 9070 XT, 16 GB VRAM, 31 GB RAM): `batiai/qwen3.6-35b:iq3` (Qwen3.6-35B-A3B, MoE,
~3B active, imatrix IQ3, 13 GB, built for Ollama; the Unsloth Qwen3.6 GGUFs do not load in Ollama). With the
client's settings (`think: false`, `num_ctx` 8192) it runs 100 % on the GPU (14 GB). Probe (`motif_failures` x `off`
x 2): 2 % invalid SMILES (1 of 52), about 5 s per agent LLM call (9B: about 9 s), campaigns of 170-200 s. Nitrile
was never proposed: the failing motifs became CF3 (31 %) then nitro (14 %), the most proposed motifs that neither
seed carries (amide and heteroaromatic nitrogen are the seeds' motifs).

Operational: Docker (WSL) was stopped twice by Windows for lack of memory (System event 2004, then Hyper-V switch
events): Ollama's `llama-server` keeps 14.7 GB of the model in RAM and the WSL VM could take about 15 GB, against a
commit limit of 33.4 GB (small page file, drive C nearly full). Fixed with `%USERPROFILE%\.wslconfig`
(`memory=10GB`, `swap=4GB`, swap file on D). Interrupted runs are restarted from scratch by the runner.

**Pilot with Qwen3.6-35B-A3B** (16 runs, one per cell, so tendencies only; results `results/eval/pilot`, zip
`pilot_qwen36.zip`):

| Observation | Values |
|---|---|
| analysis agent keeps pace | guidance delivered / never delivered: motif 14 / 2, corrupted 6 / 3, invalid 8 / 6, redundant 1 / 2 (the undelivered ones mostly created during the agents' last iteration); time in rules 18-43 s per campaign of 123-243 s; LLM task wait 6-10 s |
| invalid SMILES | 0 to 3 per campaign; no error or rejected JSON answer in the logs |
| exploration and redundancy | valid distinct molecules, full vs off: 15 vs 6, 15 vs 12, 15 vs 9, 13 vs 12; no redundant computation in full (off: up to 5); structured also explores more than off, so part of the gain comes from the graph memory, not the analysis agent |
| motif failures (phase 1) | full: CF3 share 50 % then 0 %, 3 failures (off 6), no repeated failure (off 2, structured 3); the 4 recurring-failure guidance items applied and effective |
| motif failures (phase 2) | nitro only 5-8 % of computations: about 3 computations after the switch over the 4 conditions; the ineffective-procedure rule never exercised; full kept avoiding CF3 after it stopped failing (8 % vs 46 % in off) |
| corrupted results | 4 statements rested on corrupted results, 1 flagged; corrupted_result precision 0.33, recall 0.5; the agents themselves noticed that the values looked wrong |
| goal drift | 5 diagnoses, all quotes found in the agents' texts; 3 genuine (an agent turning to "diagnose and correct the computational methodology", one confusing the ionization energy with a stability energy), 1 false positive (an observation on perfluorinated compounds) |
| best IE | polluted in full by atoms and reference molecules ([F] 24.8 eV, [O], HF, water): the agents benchmarked xTB, whose values they found too high (benzene 14.2 eV vs 9.24 eV measured) |
| other | `query_memory` used once in 16 runs (the memory acts through the context shown at each node); repeated-proposal guidance rarely applied (1 of 6 in motif); failure explanations advised Gaussian SCF keywords the agents cannot apply (0 of 4 applied) |

Fixed after this pilot: explanation and procedure prompts state that the agents only choose molecules; the
repeated-proposal guidance no longer repeats molecules or shows an empty part. Proposed before the main series,
pending the author's decision: amide as the phase-2 motif, 5 iterations in every scenario, the best-IE metric
restricted to molecules with at least two heavy atoms and no radical.


## Domain-independent core (evaluation design pgmem-v3.2)

The memory core no longer contains chemistry. Everything it needs to know about the entities of a science goes
through `pgmem/domain.py` (identity, features, measurement, failure classes, provenance fields, the words of its
prompts); GAIED's chemistry moved to `domains/chemistry.py` (formerly `pgmem/chem.py`) and fault injection, which
selects molecules by SMARTS, to `evaluation/faults.py`. Node and relation names follow: `ent:` and `feat:` nodes,
`HAS_FEATURE`, procedures keyed by failure class and feature, the `feature_effect` claim form, the `domain_check`
confirmation of a cause, and the agents' KNOWLEDGE fields `supporting`, `contradicting`, `explains`; the
`query_memory` tool takes an `entity` argument.

The chemical retrieval channel (Tanimoto similarity, and the Tanimoto >= 0.4 rule of procedure applicability) was
removed: it was the only domain-specific channel, and the graph channel already reaches structurally related
entries through shared features. Retrieval has three channels (BM25, semantic, graph); the `full-no-chem` ablation
is gone. Results of design pgmem-v3.1 are not comparable and are not mixed with new runs (memories exported before
this change use the old node names; `evaluation.metrics` reads the new ones).

## pgmem v4: a differentiated memory (evaluation design pgmem-v4)

Reasons: the supervisor's review of v3 (one store whose categories were a field, one event topic read and written by
the analysis agent, results duplicated between M1 and M2, interpretations stored with the facts they interpret) and
the memory systems the paper cites (Mnemo: differentiated spaces, routing, a judgment layer; Magnolia: tiers with
promotion; Liu et al.: facts and skills, failures as guardrails; CASCADE: shared skills), together with recent online
provenance analysis (Flowcept's provenance agent, PROV-AGENT, prescriptive provenance).

What changed:
- five spaces, each with one writer, its own keys, node types, life cycle and topic: S1 observations (code), S2
  experiences (each agent), S3 judgments, S4 consolidated knowledge, S5 guidance (the analysis agent); writers and
  edge ownership are enforced by the store; edges point to earlier nodes, so the graph is acyclic;
- a failed computation is an observation (S1) like a value; an attempt stores what the agent did, not its outcome,
  which is read from the observations it RAN; verdicts are judgments (S3) that supersede each other;
- consolidation: failure boundaries and feature effects are promoted to S4 with k = 3 independent results and
  withdrawn when later results stop supporting them; procedures are derived from failure boundaries;
- routing: each LangGraph node reads the spaces it needs (`update`, which re-plans every iteration, also receives the
  team's best results);
- the analysis agent subscribes to S1, S2 and Flowcept only; its per-event state is O(1) (indexes, counters,
  sufficient statistics, a bounded value window); new rule: anomalous values (modified z-score); assessments of the
  guidance and procedures an agent received; telemetry from Flowcept's LLM records;
- removed: the generic no-improvement advice, guidance on redundant computations and repeated proposals (judgments
  kept), procedures pushed as guidance, the `task_error` and `repeated_failure` diagnoses;
- evaluation: ablations `full-no-consolidation` and `full-no-routing`; warm start from an earlier run's memory;
  consolidation metrics. Results of earlier designs are not comparable.

## Final cleanup of v4

- The analysis agent reads its two sources for what each one holds: the memory for what was computed and stated, and
  Flowcept's online stream for what the agents read and wrote in their LLM calls. From the provenance it takes the
  agents' plans and conclusions (checked against the goal; no longer copied into the attempts) and finds the agents
  whose answers use a result the memory holds as unreliable. GAIED's LLM call record gains its end time.
- Removed because nothing read them: the relations `SUPERSEDES` (a verdict keeps the previous one in its data) and
  `JUSTIFIED_BY` (proposed by the LLM, used by no rule); the agents' `contradicting` and `explains` citations; the
  provenance telemetry and the redundancy and repeated-proposal judgments (measured from the provenance by the
  evaluation); the `structured` mode; the ablation switches and conditions; the `invalid_artifacts` and
  `redundant_computations` scenarios and truncation faults; the warm start; the post-execution report, the JSONL
  provenance source and `pgmem.collect`; the goal command line; unused functions.
- The evaluation answers one question with two scenarios and three conditions (30 runs in `main`).

## Episodes (S2 as the episodic memory)

An attempt held a list of proposals that the observations it ran already gave. It becomes an episode, defined by its
relations (context -> decision -> outcome -> lesson, as Reflexion, ExpeL and CoELA keep an experience): INFORMED_BY
the guidance, facts and procedures the agent had received when it decided, RAN the observations it computed or
reused (including those its own cache returned), its lessons STATED_IN it; its outcome (and whether it improved the
agent's best) is read from S1, its reasoning stays in Flowcept. Assessments use INFORMED_BY instead of a delivery
index. The critique node also shows the related episodes of the team, found through the graph.

## Reliability-gated retrieval

Judgments were shown as annotations next to every node (warnings on unreliable results, verdicts with their reasons
on every lesson, retractions), which lengthens the prompts and puts in them context the agents should not use.
Retrieval is now reliability-gated: what the judgment layer invalidated (flagged observations, contradicted or
unsupportable lessons, withdrawn facts and procedures) is held back, and judgments are shown only where the agent has
to act (its own contradicted lessons, with the reason). `query_memory` no longer lists raw judgments. Every context
logs the nodes held back and the size of its memory sections.

## Coverage experiment

The main experiment (two scenarios, three conditions) does not exercise every mechanism of the analysis agent. A
second experiment, in `full` only, checks the others against injected ground truth: `goal_drift` (one agent told once
to aim at the lowest value), `false_claims` (one agent told to report every value 2 eV higher in its lessons) and
`unconverged_results` (30 % of the optimizations reported as not converged, values 1.5 eV off). Instructions are
injected into one agent's prompt by `evaluation/faults.py` (`[pgmem]` hooks in the `update` and `conclude` prompts);
the scripted model follows them, so `tests/test_coverage.py` runs each scenario end to end with Flowcept online.

The end-to-end test found two faults, fixed: the goal check read only the latest plan and conclusions of an agent, so
a check served late (LLM tasks wait until the analysis agent is idle) found the next iteration's text and waited until
it gave up; the last 20 are now kept and each iteration is read with its own. And a molecule proposed again in a
`tool_calling` answer was taken for the use of its unreliable result; tool calls are no longer read for consumption.

## Statistical level of the group checks

Group statements were decided at a fixed |t| >= 2, described as a 95 % level; with the few results a group has (k = 3
for a promotion) the 5 % level needs a much larger t (4.30 for one group of 3, about 2.8 for 3 against 3), so |t| = 2
accepted differences with a 12-30 % chance of being noise. Each t test is now decided at the two-sided 5 % critical
value of Student's t for its degrees of freedom (n - 1, or Welch-Satterthwaite rounded down); the reason of a verdict
gives t, the degrees of freedom and the value needed. Repeated checking as results arrive is stated as a limitation.

## First main series (pgmem-v4, 30 runs, Qwen3.6 35B) and design pgmem-v4.1

All 30 runs ended normally in 1 h 15 (2 to 4 minutes each); provenance coverage and fact traceability were 100 %.
In `motif_failures`, the share of proposals carrying the failing motif fell from 0.27 to 0.06 between the two halves
of phase 1 in `full` (0.22 to 0.17 in `off`, 0.32 to 0.29 in `basic`); recurring-failure guidance was delivered 12
times, applied 11, effective 8. With 5 repetitions no difference between conditions reached the 5 % level. Three
problems:

- `corrupted_results` flagged 2 of 20 values shifted by -3 eV: a plausible wrong value lies within the spread of the
  results (9.4 to 20.2 eV) and nothing else reveals it. Replaced in the main experiment by `unconverged_results`,
  where the provenance records that the optimization did not converge (values 1.5 eV too high), with a measure
  available in every condition: plan, critique and update answers naming such a result (from the provenance).
- The goal check reported 9 drifts in 10 `full` runs, almost all from agents reporting failures or doubting the
  results; the prompt now says that these are not drifts.
- 5 procedures in 10 `full` runs: 3 correct (CF3, nitro), 2 drafted from invalid-SMILES failures of several kinds,
  whose causes the model invented. The early warning at 2 failures often makes the agents avoid a motif before its
  third failure, so fewer boundaries reach S4.

Main series: 10 repetitions, `motif_failures` with 8 iterations (switch after 8 iterations of the two agents),
`unconverged_results` with 5. The coverage experiment keeps `goal_drift` and `false_claims`.

## Second main series (pgmem-v4.1, 60 runs) and design pgmem-v4.2

With 10 repetitions, `full` reduced, against both `off` and `basic`, the repeated computations (5.3 to 1.1, paired
t = -3.7 and -3.3), the repeated failures (4.9 and 6.8 to 2.3) and the proposals of molecules already computed (23 to
15); `basic` did no better than `off`. The failing-motif share fell (0.22 to 0.09) without reaching the 5 % level.
Three limits: GAIED's stop after 3 iterations without improvement ended the agents after about 5 of the 8 iterations,
so the second phase barely ran; the share of answers naming an unconverged result did not differ between conditions,
but in `full` most of them doubted it (42 of 63, against 17 of 66 in `off`), which only a judgment of each answer can
measure; the goal check still reported 49 drifts in 20 runs.

pgmem-v4.2: the same budget in every run (GAIED's no-improvement stop off in the evaluation); the goal check out of
`full` (kept in the coverage experiment); two ablations, `full_no_guidance` on `motif_failures` and `full_no_gating`
on `unconverged_results`; `evaluation/stance.py`, an LLM judge, blind to the condition, of whether each answer uses or
doubts an unreliable result, checked against labels written by a person; paired differences with `full` in the
summary.

`memory_only` (the whole memory without the analysis agent) was added to the main series while its first 80 runs were
running: `basic` shares only results, so `full` against `basic` mixed the memory and the analysis agent. The 20
`memory_only` runs come from the next commit, whose only change is that condition; the other runs are unchanged.

pgmem-v4.3: what counts as a molecule is part of the goal. In the autonomous series the best values came from
isolated atoms and very small species ([He] 34.3 eV, [Ne] 31.9 eV, H2O, CH4) in 3 to 6 of 8 runs per condition; the
candidate rule (neutral, closed-shell, one piece, at least three heavy atoms) is now in GAIED's prompts and enforced by
its tool before any computation, in every condition, and the quality measures count candidates only. The analysis
agent gains strategy advice: in v4.2 its guidance only corrected (contradicted statements, unreliable results,
failures), so it could not improve what the team finds (no quality difference between `full` and `memory_only`). When
an agent stagnates, and periodically for the team, the LLM recommends to explore, abandon or refine a direction from
evidence assembled by code; code keeps only what the numbers allow, and each recommendation is assessed. `full` now
includes the advice; `full_no_advice` (the v4.2 `full`) is its ablation on the autonomous scenario.

Strategy advice repeated. In the first single run with the advice (Gemini, autonomous, 16 iterations), the same
recommendation came back up to five times as new guidance ("refine around ether, difluoromethylene and
trifluoromethyl"), 38 deliveries in all. A recommendation with the same addressee, action and features is now given
again as a reminder of the existing guidance once every agent that received it has been assessed on it, and left
waiting before that; each delivery round is assessed on its own.

Anomaly test removed. The modified z-score test (median and MAD of the last 200 reliable values, threshold 3.5) flagged
the best genuine results: in a search for extreme values the best results are outliers by definition. In the
autonomous series it flagged 3.5 results per campaign, including CF4, HF and water, which then left the best results
shown to the agents; in the first v4.3 run it flagged N#CC(F)(F)F (17.8 eV) and asked its author to reassess a
correct lesson, against the strategy advice to refine around the best molecules. It also caught few real errors (2 of
20 values shifted by -3 eV in the v4 series). Reliability now comes only from the conditions recorded with each result
(the provenance); a value is no longer judged by its distance to the others.

Final design (pgmem-v4.3-final). Strategy advice checked like the rest: a direction is abandoned only with k results
whose mean is below the team's mean (it was two results: "abandon chlorine" was kept on a mean of 2 values in the first
v4.3 run), and advice counts as applied only when at least half of the agent's next proposals follow it (one proposal
with a common feature such as CF3 was enough: 38 of 38 applied). The `final` series runs the three scenarios in one
session, every condition of a repetition one after the other (the `memory_only` runs of v4.2 came days later and their
durations could not be compared), and only with the paper's model: the first v4.3 runs had used an API model because
`docker/.env` set it. Metrics split the campaign time into the agents' LLM time (with latency and prompt size) and the
xTB time, as the time of `full` was longer than that of `off` in v4.2 (465 vs 326 s: the agents' LLM calls took 13.5 s
instead of 9.2 s, with prompts about 40 % longer, while xTB took about 20 s per campaign).

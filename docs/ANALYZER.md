# The analysis agent: observe, reconstruct, detect, verify, diagnose, intervene, report

The analysis agent (`pgmem/analyzer.py`) is a separate process next to GAIED's scientific agents. It reads what they
do (memory events in Redis, Flowcept provenance), finds problems, checks claims against the results, explains the
causes, and sends guidance back. This page describes what it does, rule by rule. The memory it reads and writes is
described in `docs/PGMEM.md`.

## Pipeline

```
 Flowcept provenance ──► OBSERVE ──► RECONSTRUCT ──► DETECT ──► VERIFY ──► DIAGNOSE ──► INTERVENE ──► REPORT
 memory events (Redis)   events,     hierarchy       rules on   verdicts   evidence,     guidance      findings with
                         records     tree, chains    results,   of the     impact,       with action,  severity, action,
                                                     failures,  claims     causes,       procedures,   evidence, place,
                                                     behaviour                          pre-flight    cause
```

| Stage | What it does | Where |
|---|---|---|
| Observe | reads new memory events and provenance records; deterministic rules first, the LLM queue only when no event waits | `Analyzer.step`, `provenance.py` (`JsonlProvenance`, `StreamProvenance`) |
| Reconstruct | the execution as a hierarchy campaign → workflow → graph run → node → tool call / computation; the chain from any task to its topmost ancestor, with agent and node metadata; the node sequence of a workflow | `ProvenanceIndex.tree`, `.path`, `.nodes`, `.sequence` |
| Detect | rules on results, failures, proposals, attempts and on the execution (loops, retry storms, slow tasks) | `Analyzer._on_*`, `_behaviour` |
| Verify | deterministic, evidence-based checking of claims: the LLM puts a statement in one of four forms (value, bound, comparison, feature effect), code computes the verdict (supported, contradicted, inconclusive); values outside the configured bounds make a result unreliable | `verification.py`, `policy.range_issues` |
| Diagnose | every finding is a diagnosis linked to its evidence (`DIAGNOSED_FROM`), with its impact (what rests on it), the Flowcept chain where it happened, and a proposed or confirmed cause | `Analyzer._diagnose`, `_impact`, `_chain` |
| Intervene | guidance to the agents with a severity and an action; procedures for recurring failures; a judgement of whether guidance was applied and effective; an optional pre-flight check | `_guide`, `_judge_guidance`, `pgmem/preflight.py` |
| Report | findings sorted by severity with evidence, affected tasks, place and cause; summaries by severity and action; the provenance tree; pre-flight counters | `post_execution`, `write_report` |

## Severity and action

Every diagnosis and every guidance carries two labels (`pgmem/policy.py`). They are stored in the diagnosis `context`
and the guidance `check`, so the memory's schema is unchanged.

| Action | Meaning |
|---|---|
| `allow` | nothing to prevent; information |
| `retry` | try again or change the approach (a new iteration, another proposal) |
| `block` | do not run or use the thing the finding is about (an entity, a result) |
| `stop` | stop the run or the loop that produced the finding |
| `ask_human` | a person decides (scientific contradiction, goal drift) |

Severity is `low`, `medium` or `high`. A finding with statements or procedures resting on it (impact analysis) is
escalated by one level. The defaults below are in `policy.RULE_POLICY`; a test checks that every rule the analysis
agent emits has an entry.

## Rules

| Rule | Trigger | Source | Severity | Action |
|---|---|---|---|---|
| `redundant_computation` | the same entity computed more than once | memory, provenance | low | block |
| `invalid_artifact` | a result with a data-quality issue (not converged, no value) | memory | high | block |
| `out_of_range_value` | a value outside the physical bounds (`PGMEM_VALUE_BOUNDS`) | memory | high | block |
| `repeated_failure` | the same entity failed at least twice | memory | medium | block |
| `recurring_failure` | one failure class on entities sharing a feature | memory graph | medium | block |
| `failure_explanation` | an LLM's candidate explanation of a pattern | LLM queue | low | allow |
| `repeated_proposals` | proposals of entities already measured or failed | memory | low | block |
| `claim_contradicted`, `claim_contradicted_by_new_result` | a statement whose verdict is contradicted | verification | high | ask_human |
| `knowledge_on_unreliable_result` | a statement resting on an unreliable result | memory graph | medium | retry |
| `procedure_no_longer_effective` | a procedure that worked before and no longer does | guidance judgement | medium | ask_human |
| `no_improvement` | two iterations without improving the best result | memory | low | retry |
| `moving_away_from_goal` | each of the last 3 iterations scored worse | memory | medium | retry |
| `goal_drift` | the plan contradicts the goal, with a quote found in the agent's text | LLM + code check | medium | ask_human |
| `llm_without_tool_calls` | an LLM call asked for tools and returned none | provenance | low | retry |
| `retry_storm` | `PGMEM_STORM_N` such calls in a row in one workflow | provenance | medium | stop |
| `loop_detected` | a cycle of 1 to 3 nodes repeated `PGMEM_LOOP_N` times without a progress node | provenance | medium | stop |
| `duration_outlier` | a task slower than median + 5 × MAD of at least 5 earlier tasks of the same activity | provenance | low | allow |
| `task_error` | a Flowcept task of any kind, computations included, ended in ERROR | provenance | medium | retry |

Notes on the behaviour detectors:

- **Loops.** The normal repetition of iterations (plan, tool_calling, simulate, conclude, ...) is not a loop: a cycle
  that contains a progress node (`PGMEM_PROGRESS_NODES`, default `simulate,conclude`) is never reported. Only a cycle
  that turns without computing or concluding is. One diagnosis per workflow and cycle.
- **Retry storm.** The agent retries a tool-less LLM answer `TOOL_CALL_RETRIES` times; the default threshold is the first
  call plus its retries, i.e. the agent gave up for this iteration. Any other LLM call of the workflow ends the series:
  one that returned tool calls, or one that asked for no tools (`has_tools` false).
- **Outliers.** `duration > median + 5 × MAD`, where MAD is the unscaled median absolute deviation of the earlier tasks
  of the same campaign, subtype and activity (the latest 200). LLM calls are left out (their duration follows the
  prompt, not the activity). Constant durations (MAD of 0) never report.
- **Order.** The series and the durations follow the order in which records reach the analysis agent.

## Provenance and memory together

- Each diagnosis stores `provenance_chain`: the Flowcept tasks from the topmost known ancestor down to the task of its
  first known reference (for example `simulate > compute_ionization_energy`). Each element carries Flowcept's
  `agent_id`, `source_agent_id`, `node_name` (the compute host in GAIED's records) and `custom_metadata`, plus `agent`
  and `graph_node` read from that metadata, when present. The report recomputes the chain from the whole provenance, so
  a finding made before its provenance arrived still gets its place.
- A `task_error` diagnosis is linked (`DIAGNOSED_FROM`) to the memory failures of the same Flowcept task, whichever of
  the two arrives first.
- `llm_without_tool_calls` and `retry_storm` findings list `related_failures` in the report: the memory failures of the
  same agent in the same campaign. An LLM call and a computation never share a task id (nor, in GAIED, a Flowcept
  workflow id), so this is co-occurrence, **not** evidence of a cause, and no `DIAGNOSED_FROM` edge is created.
- A repeated finding keeps one diagnosis; the report's `affected_tasks` includes the tasks of later occurrences
  (the list is capped at 20).
- The Flowcept hierarchy of the GAIED files: a `campaign` contains workflows (the Academy workflow and the LangGraph
  workflow of each agent are separate); a graph workflow contains a graph run (the shared parent of the LangGraph
  nodes: plan, tool_calling, simulate, conclude, should_continue); tool calls are children of `simulate`; LLM calls
  carry no parent and no start time, so they are listed under the workflow in the order they arrived.

## Robustness and cost

- A failure of a provenance rule or of a behaviour detector is logged and never stops the analysis agent. A failed rule
  is tried 3 times, then counted in `provenance_errors`.
- The provenance window is bounded (20 000 records) and indexed by workflow, parent and entity. The behaviour detectors
  look only at what is next to a new record, so their cost per record does not grow with the campaign.
- The report's `overhead`: `event_seconds` (memory events and LLM tasks), `llm_task_seconds` (the LLM part of it),
  `provenance_seconds` (online provenance reading, rules and detectors), `post_provenance_seconds` (the same when the
  files are read after the run), `task_wait_seconds`, `provenance_records`, `provenance_errors`, `llm_calls`, `tasks`.
  It does not include the idle polling of Redis, the Flowcept subscriber thread or the process's memory.

## Scientific range check

`PGMEM_VALUE_BOUNDS="lo,hi"` (or a `value_bounds` attribute of the domain) gives the physical bounds of the measured
quantity. It is a sanity check against a bound you supply, not an independent validation of the calculation. A finite value outside them becomes an `out_of_range_value` diagnosis of type `data_quality` about that
result. The memory already treats a result with such a diagnosis as unreliable (`retrieval.unreliable`), so verdicts and
retrieval ignore it, without any change on the memory side. Unset (the default): no check.

For GAIED's ionization energy in eV, `PGMEM_VALUE_BOUNDS=0,25` is a suggested broad sanity range (helium, the atom
with the highest first ionization energy, is at 24.6 eV). It is not a universal proof of physical validity, and a
semi-empirical method such as GFN2-xTB has its own systematic deviations. Confirm the bound with the domain expert before
using it in an evaluation.

## Pre-flight check (optional)

`pgmem/preflight.py` answers "should this entity be computed at all?" from what the memory already holds. It is **not
wired into the workflow**: with `PGMEM_PREFLIGHT` unset or `off`, nothing changes. Modes: `off`, `warn` (logs and
counts, never stops), `block`.

Reusing an existing result is not its job: `MemoryClient.claim_or_wait` does that. Call the check **only after**
`claim_or_wait` returned no value.

| Check, in this order | Result |
|---|---|
| the entity is not well-formed | block |
| the entity failed at least twice | block |
| a guidance for this agent with action `block` lists the entity in `avoid_keys` | block |
| a guidance names a failure class and a feature the entity has | allow, with a warning (the entity is untested) |

A blocked entity writes nothing to the memory (it is not a failure); one `preflight` event is emitted and the analysis
agent counts `preflight_blocked`, `preflight_warned` and `preflight_warnings`.

### Optional integration

In `compute_ionization_energy` (`mol_design_agents.py`), insert this after the `claim_or_wait` block (after the
`if reused is not None:` return). It releases the lock before raising. The `simulate` node turns the exception into the
tool's result text, so the agent sees the reason instead of a number:

```python
        if memory is not None:
            from pgmem.preflight import preflight
            try:
                decision = preflight(memory.s, smiles, memory.agent)
                if decision.action == 'block':
                    raise RuntimeError(f'blocked by the pre-flight check: {decision.reason}')
            except Exception:
                memory.release(smiles, claim)
                raise
```

This snippet is not applied in this branch and has not been run inside the workflow: the workflow is outside the
analysis agent.

## Configuration added

| Variable | Default | Meaning |
|---|---|---|
| `PGMEM_PREFLIGHT` | `off` | `off`, `warn`, `block` |
| `PGMEM_VALUE_BOUNDS` | unset | `lo,hi` physical bounds of the measured quantity |
| `PGMEM_LOOP_N` | `3` | repetitions of a stalled node cycle that make a loop |
| `PGMEM_STORM_N` | `TOOL_CALL_RETRIES + 1` | consecutive tool-less LLM calls that make a retry storm |
| `PGMEM_PROGRESS_NODES` | `simulate,conclude` | nodes that count as progress |

## Report

`python -m pgmem.analyzer --post` writes `analysis_<time>.json` and `.md`. Per finding: rule, text, severity, action,
problem type, epistemic status, evidence ids, affected memory nodes and Flowcept tasks, the Flowcept chain, and the
cause when one is known (the explanation of a failure pattern, or a cause confirmed by a deterministic check). Summaries:
`severity_summary`, `action_summary`, `provenance_tree` (campaigns, workflows, tasks, tasks by type, depth),
`preflight`, `overhead`. Findings also carry `agent` and `related_failures`. The
Markdown lists findings most severe first. The keys of earlier reports stay.

## Tests

```bash
for t in tests/test_*.py; do python $t; done     # needs Redis; the Flowcept test needs GAIED's Flowcept (docker/Dockerfile)
```

`test_analyzer_extra` covers severity and action, the policy table, the range check, pre-flight, the hierarchy, the
detectors, the correlations, robustness, overhead and the report (scripted LLM, no xTB).

## Limitations

- Guidance is advice. Only the optional pre-flight check can stop a computation, and only when the workflow calls it.
  The actions `stop`, `retry` and `ask_human` are labels: nothing enforces them.
- The provenance rules send no guidance: a loop or a storm is a diagnosis with an action `stop`.
- Offline (JSONL) provenance arrives after the run, so the behaviour detectors then report after the fact; the online
  channel reports as the records arrive. Records published while the analysis agent is not listening are lost to it,
  and the state of the detectors is not kept across a restart.
- LLM calls have no start time in Flowcept's records, so they cannot be placed inside a node of the tree.
- The behaviour detectors are bounded per record; some memory rules still read all results, failures or guidance, so
  their cost grows with the memory.
- Claim verification is limited to four forms. `feature_effect` uses a fixed |t| >= 2 with at least 2 results per
  group, which does not give 95 % confidence for small samples, and a difference between groups does not show that the
  feature caused it (confounders).
- The bounds, the loop and storm lengths and the outlier threshold are settings or constants, not tuned on a campaign.
- Detection accuracy, false positives, overhead and the effect of the interventions have not been evaluated yet.

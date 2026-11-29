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
| Reconstruct | the execution as a hierarchy workflow → graph run → node → tool call / computation; the chain from any task to its topmost ancestor; the node sequence of a workflow | `ProvenanceIndex.tree`, `.path`, `.nodes`, `.sequence` |
| Detect | rules on results, failures, proposals, attempts and on the execution (loops, retry storms, slow tasks) | `Analyzer._on_*`, `_behaviour` |
| Verify | statements get a verdict computed by code (value, bound, comparison, feature effect); values outside the physical bounds make a result unreliable | `verification.py`, `policy.range_issues` |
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
| `llm_without_tool_calls` | one LLM call asked for tools and returned none | provenance | low | retry |
| `retry_storm` | `PGMEM_STORM_N` such calls in a row in one workflow | provenance | medium | stop |
| `loop_detected` | a cycle of 1 to 3 nodes repeated `PGMEM_LOOP_N` times without a progress node | provenance | medium | stop |
| `duration_outlier` | a task far slower than similar tasks (modified z-score above 3.5, at least 5 tasks) | provenance | low | allow |
| `task_error` | a Flowcept task ended in ERROR | provenance | medium | retry |

Notes on the new behaviour detectors:

- **Loops.** The normal repetition of iterations (plan, tool_calling, simulate, conclude, ...) is not a loop: a cycle
  that contains a progress node (`PGMEM_PROGRESS_NODES`, default `simulate,conclude`) is never reported. Only a cycle
  that turns without computing or concluding is.
- **Retry storm.** The agent retries a tool-less LLM answer `TOOL_CALL_RETRIES` times; the default threshold is the first
  call plus its retries, i.e. the agent gave up for this iteration.
- **Outliers.** The modified z-score of Iglewicz and Hoaglin is robust to the outliers themselves and has no scale to
  tune. LLM calls are left out (their duration follows the prompt, not the activity). Constant durations (MAD of 0)
  never report.

## Provenance and memory together

- Each diagnosis stores `provenance_chain`: the Flowcept tasks from the topmost known ancestor down to the task of its
  first known reference (for example `simulate > compute_ionization_energy`). The report recomputes it from the whole
  provenance, so a finding made before its provenance arrived still gets its place.
- A `task_error` diagnosis is linked (`DIAGNOSED_FROM`) to the memory failures of the same Flowcept task, whichever of
  the two arrives first.
- The Flowcept hierarchy of the GAIED files: a `workflow` (one per agent's graph) contains a graph run (the shared
  parent of the LangGraph nodes: plan, tool_calling, simulate, conclude, should_continue), the computation tasks are
  children of `simulate`; LLM calls carry no parent and no start time, so they are listed under the workflow in the
  order they arrived.

## Scientific range check

`PGMEM_VALUE_BOUNDS="lo,hi"` (or a `value_bounds` attribute of the domain) gives the physical bounds of the measured
quantity. A finite value outside them becomes an `out_of_range_value` diagnosis of type `data_quality` about that
result. The memory already treats a result with such a diagnosis as unreliable (`retrieval.unreliable`), so verdicts and
retrieval ignore it, without any change on the memory side. Unset (the default): no check.

For GAIED's ionization energy in eV, the values in `output/` lie between about 12 and 16 eV. A conservative bound that
no ordinary neutral molecule leaves is `0,25` (the first ionization energy of the helium atom, the highest of all atoms,
is 24.6 eV): `PGMEM_VALUE_BOUNDS=0,25`. Confirm the bound with the domain expert before using it in an evaluation.

## Pre-flight check (optional)

`pgmem/preflight.py` answers "should this entity be computed at all?" from what the analysis agent already stored. It
is **not wired into the workflow**: with `PGMEM_PREFLIGHT` unset or `off`, nothing changes. Modes: `off`, `warn`
(logs and counts, never stops), `block`.

| Check, in this order | Result |
|---|---|
| a reliable result exists | allow (the memory reuses it at no cost) |
| the entity is not well-formed | block |
| the entity failed at least twice | block |
| a guidance for this agent with action `block` lists the entity in `avoid_keys` | block |
| a guidance names a failing feature the entity has | allow, with a warning (the entity is untested) |

A blocked entity writes nothing to the memory (it is not a failure); one `preflight` event is emitted and the analysis
agent counts `preflight_blocked`, `preflight_warned` and `preflight_warnings`.

### Optional integration

To enforce it, call it at the start of the computation tool, before the memory lock (`compute_ionization_energy` in
`mol_design_agents.py`). The `simulate` node turns an exception into the tool's result text, so the agent sees the
reason instead of a number:

```python
memory = getattr(self, 'memory', None)
if memory is not None:
    from pgmem.preflight import preflight
    decision = preflight(memory.s, smiles, memory.agent)
    if decision.action == 'block':
        raise RuntimeError(f'blocked by the pre-flight check: {decision.reason}')
```

This snippet is not applied in this branch: the workflow is outside the analysis agent.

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
`severity_summary`, `action_summary`, `provenance_tree` (workflows, tasks, tasks by type, depth), `preflight`. The
Markdown lists findings most severe first. The keys of earlier reports stay.

## Tests

```bash
python tests/test_analyzer_extra.py     # severity and action, policy table, range check, pre-flight, hierarchy,
                                        # loops, retry storms, outliers, correlation, report (scripted LLM, Redis)
```

The earlier tests (`test_graph`, `test_pgmem`, `test_generic_domain`) pass unchanged.

## Limitations

- Guidance is advice. Only the optional pre-flight check can stop a computation, and only when the workflow calls it.
- Guidance from the new provenance rules is not sent: a loop or a storm is a diagnosis with an action `stop`, because a
  Flowcept workflow is not tied to one agent name.
- Offline (JSONL) provenance arrives after the run, so the behaviour detectors then report after the fact; the online
  channel reports as the records arrive.
- LLM calls have no start time in Flowcept's records, so they cannot be placed inside a node of the tree.
- The range bounds, the loop and storm lengths and the outlier threshold are settings; their defaults are justified
  above, not tuned on a campaign.

# pgmem: a provenance-grounded, differentiated memory and an online analysis agent for GAIED

`pgmem` gives GAIED's scientific agents a shared, persistent memory and adds an independent analysis agent that
judges what the agents observe and say, consolidates what holds into reusable knowledge, and guides the agents during
the campaign. The memory is organized in five **spaces** separated by who writes them and what question they answer;
the nodes of all spaces form one property graph in Redis, whose typed edges link every interpretation to the
observations it rests on, and every observation to its Flowcept task. Provenance stays in Flowcept: the memory refers
to it, it never copies it. The core knows no particular science (`pgmem/domain.py`); GAIED's chemistry is one
implementation of the domain interface (`domains/chemistry.py`).

```
   xTB tool (code) ──► S1 observations ──┐ topic S1                 Flowcept stream (tasks, LLM calls)
   agents ─────────► S2 episodes ────────┤ topic S2                          │
                                         ▼                                   ▼
                     ┌──────────────── analysis agent (subscribes to S1, S2, Flowcept only) ───────────────┐
                     │ monitor (O(1) rules) · judge (verdicts, assessments, goal) · consolidate · prescribe │
                     └──────┬───────────────────────────┬──────────────────────────────┬──────────────────┘
                            ▼                           ▼                              ▼
                     S3 judgments                S4 consolidated knowledge        S5 guidance
                                                 (promotion, k results)          (inbox per agent)
   agents read, per LangGraph node:  plan ← S4, S1 · critique ← S2, S3 · update ← S5, S4, S1 · query_memory ← all
```

## 1. Requirements and how they are met

| Requirement (supervisor's review, related work) | Design answer |
|---|---|
| Categories must be real, not a field of one store | Five spaces, each with its own keys, node types, life cycle and topic; a space has a single writer, enforced by the store |
| Separate information by source; do not mix facts and interpretations (a diagnosis is not a failure) | S1 is written by code only, S2 by each agent for itself, S3-S5 by the analysis agent only; a failed computation is an observation (S1), its diagnosis a judgment (S3) |
| No loop through a single topic | One topic per space; the analysis agent subscribes to S1 and S2 only and never reads what it writes; edges always point to earlier nodes (an acyclic graph) |
| No redundancy | One observation per computation (repeats merged); what derives from S1 (best value, improvement of an iteration) is computed at read time, never stored; no rule re-states a failure |
| A real memory, not a file of entries | Typed relations across spaces, a code-verified life cycle (candidate → judged → consolidated → withdrawn), routing of reads by task, retrieval with completion |
| Differentiated spaces, routing by provenance, an explicit judgment layer (Mnemo [3]) | S1-S5 by role; each LangGraph node reads only the spaces it needs; S3 holds judgments apart from what they judge |
| Tiers with promotion criteria (Magnolia [5]) | Promotion from S2/S1 to S4 by a rule checked by code against the measurements, with k independent results |
| Facts vs skills; failures as guardrails (Liu et al. [7]); shared skills (CASCADE [4]) | S4 holds facts (feature effects, failure boundaries) and procedures derived from failure boundaries, shared by all agents, with their record |
| Online provenance analysis (Flowcept agent, PROV-AGENT, prescriptive provenance [9]) | A streaming consumer with bounded, incremental state; judgments stored only for detected problems, with references to the Flowcept tasks; agent decisions linked to their downstream outcomes |

## 2. The five spaces

| Space | Question | Writer | Nodes | Life cycle | Read by |
|---|---|---|---|---|---|
| S1 observations | What happened? | code (the tool wrapper) | `obs`: entity, outcome (a value or a failure class), conditions, agent, iteration, Flowcept task | immutable; a repeated identical computation is merged (its task appended) | the tool (reuse, lock), `tool_calling`, `plan`, `update`, the analysis agent |
| S2 episodes | What did each agent experience? | each agent, for itself | `att`: an episode, one iteration as context → decision → outcome → lessons: `INFORMED_BY` what the agent had received, `RAN` the observations it computed or reused, its time, a reference to its `conclude` LLM call; `clm`: a lesson `STATED_IN` the episode, with its declared epistemic status, scope, uncertainty, the results it cites in support | immutable; lessons are candidates | `critique`, the analysis agent |
| S3 judgments | What does the analysis agent conclude? | analysis agent | `jdg` of kind diagnosis, verdict, assessment, explanation, retraction | append-only: a new verdict on a claim records the previous one | `critique` (verdicts on statements), completion of every node |
| S4 consolidated | What does the team know and know how to do? | analysis agent, by promotion only | `fact` (feature effect, failure boundary), `proc` (procedure for a failure class and feature) | promoted, then possibly withdrawn by a retraction (S3) | `plan`, `update` |
| S5 guidance | What should an agent do now? | analysis agent | `gd`: message, target agent or all, problem type, machine-checkable expectation | delivered once per agent (inbox cursor), then assessed (S3) | `update` |

Why five and not fewer: merging S1 and S2 would put measurements and the agents' words in one space (the
contamination the review pointed out); merging S3 and S4 would put every judgment, including transient ones, among
what the team relies on; S5 is a channel, not knowledge, and its outcome is a judgment (S3). Why not more: every space
has a distinct writer or a distinct life cycle, and every rule or read uses exactly the spaces it needs.

In the terms of CoALA (working, episodic, semantic and procedural memory), S2 is the **episodic** memory, the
facts of S4 the **semantic** memory and its procedures the **procedural** memory; the agents' prompts are their
working memory. An episode follows what Reflexion, ExpeL and CoELA keep of an experience (the situation, the action,
its outcome, the lesson drawn) without copying what is elsewhere: the outcome is read from S1 through `RAN`, the
reasoning stays in Flowcept (a reference), and the lesson is a structured statement that code can check, rather than
free reflective text. Episodes of one agent are shown to the others (`critique`), as ExpeL recalls past experiences
when deciding; the passage from episodic to semantic memory (promotion to S4) keeps the edges to the episodes and
observations it came from, so no knowledge loses its source.

Two reliability axes stay independent: the **epistemic status** an author declares (`observation`, `hypothesis`,
`explanation`, in S2 and in the analysis agent's own nodes) and the **verdict** computed by code (`supported`,
`contradicted`, `inconclusive`, a judgment in S3). A claim never changes; what the results say about it does.

## 3. The graph and its invariants

Thirteen typed relations, in six families (`pgmem/graph.py`), each read by at least one mechanism:

| Family | Relation | Source → target |
|---|---|---|
| association | `ABOUT` | obs, clm, jdg, fact, proc → entity or feature |
| | `HAS_FEATURE` | entity → feature (from the domain) |
| episode | `RAN` | episode → the observations of its decision (computed, or reused: edge property) |
| | `INFORMED_BY` | episode → the guidance, facts and procedures the agent had received when it decided |
| | `STATED_IN` | lesson (claim) → the episode it was drawn from |
| evidence | `SUPPORTED_BY` | claim (cited by its author, origin llm), verdict and fact (checked, deterministic) → observation |
| | `CONTRADICTED_BY` | verdict (checked) → observation |
| | `EXPLAINS` | explanation (judgment) → the failed observations it proposes to explain |
| judgment | `JUDGES` | judgment → what it is about (claim, observation, episode, fact, procedure, guidance) |
| | `BASED_ON` | judgment → what it rests on |
| consolidation | `PROMOTED_FROM` | fact → the claim, verdict, diagnosis and observations it was promoted from |
| | `DERIVED_FROM` | procedure → its failure boundary |
| prescription | `APPLIES` | guidance → the judgment, fact or procedure it applies |

Invariants, checked at every edge creation (`MemoryStore.link`): **ownership** (an edge is written by the writer of
its source node), **layering** (an edge points to a node that existed before its source: the graph is acyclic by
construction, and every interpretation reaches its observations by following edges forward), **typing** (only the
combinations above). Every edge has an origin: `deterministic` (code) or `llm` (an agent's citation, an explanation, a
justification); only deterministic evidence counts in a verdict. The citations an agent makes stay on its claim (S2);
the evidence the code finds sits on the verdict (S3): declared and checked evidence are never mixed.

What rests on a node (impact analysis) is reached by following the `IMPACT` relations backwards (`SUPPORTED_BY`,
`BASED_ON`, `PROMOTED_FROM`, `DERIVED_FROM`, `APPLIES`), up to 3 steps: an unreliable
observation reaches the claims that cite it, the verdicts that used it, the facts promoted from them, the procedures
they justify and the guidance that applies them.

## 4. Life cycle: from observation to consolidated knowledge

Agents hypothesize, code verifies, the analysis agent consolidates:

1. **Observation** (S1): the tool writes the outcome of each computation.
2. **Candidate** (S2): an agent states what it concludes (`KNOWLEDGE` block of `conclude`), with the evidence it cites.
3. **Judgment** (S3): the LLM only puts the statement in a checkable form; code decides the verdict on reliable
   observations (section 6). Failures are diagnosed as patterns.
4. **Promotion** (S4), with k = `PGMEM_PROMOTION_K` = 3 independent results:
   - *failure boundary*: k distinct entities with a feature failed with the same failure class, and more of them
     failed than succeeded (a class-level boundary when no feature is shared);
   - *verified generalization*: a statement about a group of entities whose verdict is `supported` with at least k
     entities in each group: a feature effect ("feature F increases the quantity"), a bound on a group's mean
     ("nitriles are above 12 eV on average") or a comparison with a group ("CF3 molecules are higher than nitriles").
   Only generalizations are promoted: a statement about one or two entities would copy S1. A procedure (S4) is drafted
   by the LLM for each failure boundary, `DERIVED_FROM` it.
5. **Withdrawal**: a retraction judgment (S3) `JUDGES` a fact when later results stop supporting it (the entities with
   the feature now succeed at least as often as they fail; the founding statement is no longer supported), and the
   procedures derived from it go with it; a procedure is withdrawn when it worked before and stops having its effect.
   Every agent is told (S5). Nothing is deleted or rewritten.

Why k = 3: two occurrences can be a coincidence, so the early warning (S3 diagnosis and S5 guidance) fires at two
failures, while consolidation into team knowledge waits for three; for a feature effect, Welch's test with two values
per group has almost no degree of freedom. Because S1 and S2 are immutable, the promotion can be replayed after a run
with another k from the exported memory, which gives a sensitivity analysis without new campaigns.

Why promotion by code: Magnolia promotes by recurrence, LLM confidence and human review; here every promoted fact is
backed by measurements and a deterministic test, and keeps `PROMOTED_FROM` and `SUPPORTED_BY` edges to them.

## 5. Reading the memory

**Routing.** Each LangGraph node reads the spaces its task needs:

| Node | Sections |
|---|---|
| `plan` (once) | S4 established knowledge and procedures that apply; S1 results related to the task and best results |
| `tool_calling` | S1: what the team already computed or saw fail (do not repeat); the `query_memory` tool |
| `critique` | S2 the agent's own recent episodes with their lessons and S3 verdicts; S2 related episodes of the team (found through the graph: episodes that ran the task's entities or entities with their features); S2 related lessons of the team with their verdicts; S1 related failures |
| `update` (re-plans each iteration) | S5 guidance received; S4 procedures that apply and established knowledge; S1 best results |
| `query_memory` (on demand) | S1, S2 and S4, reliability-gated, each node labelled with its space |

A hypothesis of another agent never reaches `plan` as a fact: only what was promoted to S4 does. Guidance, facts and
procedures shown are recorded as delivered (`delivered:{id}`), and the agent's next episode is `INFORMED_BY` them:
that is what it is assessed on.

**Retrieval** (`pgmem/retrieval.py`) ranks the candidates of one space with three channels (BM25; embeddings on
claims, facts, procedures and judgments; the graph around the task's entities: distance 1 for nodes about them, 2 for
nodes about their features, 3 for nodes about other entities with those features) fused by Reciprocal Rank Fusion
(k = 60, no tuned weights). No channel depends on the domain.

**Reliability-gated retrieval.** Relevance ranks, reliability gates. A candidate the judgment layer invalidated is not
shown, whatever its relevance: an observation flagged as unreliable (its conditions or the anomaly test), a lesson
the results contradict or cannot support (a checked, inconclusive verdict), a withdrawn fact or procedure. Each
exclusion is traceable to the judgment behind it, and to its observations and Flowcept tasks. LLMs are easily
distracted by context they should not use (Shi et al., ICML 2023), so the judgments are not shown as warnings next to
what they invalidate: S3 acts on what the agents see. Unlike retrieval that has a model estimate the quality of what
it found (Corrective RAG, Self-RAG), reliability here is established by code against the measurements. **Completion**
shows a node with what the other spaces say about it only where the agent has something to do with it: a failure
with its proposed explanation, a lesson with the word of its verdict ("supported", "not verified") and, to the author
of a contradicted lesson, the reason (it has to revise it), an episode as context → decision → outcome → lessons
(another agent's episode with its reliable lessons only), a fact with the number of results it was verified on, a
procedure with its record. The size of the memory sections and the nodes held back are logged with every context.

## 6. Verdicts

The LLM puts a statement in one of four forms; the check is deterministic, on reliable observations only (a value,
no data-quality issue in the domain's sense, not flagged by the analysis agent). A subject is an entity or a group,
the entities that have a feature (`feature:<name>`, from the domain's vocabulary), so the forms are generic and
cover statements about one entity and generalizations alike:

| Form | Example (chemistry) | Check |
|---|---|---|
| value | "the IE of X is about v" | \|V(X) - v\| <= tolerance (domain: 0.05 eV) |
| bound | "the IE of X is above v"; "nitriles are above 12 eV on average" | V(X) > v; for a group, a one-sample t of its mean against v |
| comparison | "X has a higher IE than Y"; "CF3 molecules are higher than nitriles" | V(X) - V(Y), undecided within the margin (domain: 0.01 eV); with a group, a one-sample t (group against an entity) or Welch's t (two groups) |
| feature effect | "a nitrile increases the IE" | Welch's t between entities with and without the feature |

Every t test needs at least 2 entities per group and is decided at the two-sided 5 % level of Student's t for its
degrees of freedom (n - 1 for one sample, Welch-Satterthwaite for two groups, rounded down): 12.7 with 2 entities,
4.30 with 3, about 2.8 for 3 against 3, so a group statement promoted with k = 3 rests on a clear difference. A
statement is re-checked as results arrive: the 5 % is the level of each check, not of the campaign (repeated testing
makes a false "supported" somewhat more likely; stated as a limitation). The design follows hypothesis-validation
agents (POPPER, Huang et al., ICML 2025): the LLM translates, code runs the test, statistics decide, because LLM
judgments alone are too liberal. A statement that fits no form is recorded as not checkable; the share of such
statements is measured (`verdict_inconclusive` with `checkable` false).

Missing or unreliable evidence gives `inconclusive`, never `contradicted`. A verdict says whether the team's current
results agree, not whether a statement is true. Scaling: values are indexed by entity and feature groups are kept as
sufficient statistics (count, sum, sum of squares), updated when an observation is admitted or withdrawn, so a check
reads O(1) state; a new observation re-checks only the statements in its scope (about its entity, or feature
effects), and a verdict node is written only when the verdict changes.

## 7. The analysis agent

An online consumer (`pgmem/analyzer.py`) of two sources: the memory (the S1 and S2 topics) and Flowcept's provenance
stream (the records of the agents' LLM calls, on the channel GAIED's deployment calls "interception"). It follows
the Flowcept provenance agent (a context manager subscribed to the streaming hub, with bounded state), PROV-AGENT
(agent decisions linked to their downstream outcomes) and prescriptive provenance [9] (anomaly detection on a stream,
provenance kept only for what is detected). The memory says what was computed and what the agents stated; the
provenance says what the agents read and wrote in each LLM call, which the memory does not copy (it keeps references
to the calls). The agent uses the provenance for two things the memory cannot see:

- **intent**: the plan (`plan`, `update` nodes) and the conclusions (`conclude` node) of each agent, read from its LLM
  calls, are checked against the campaign goal (goal drift); the last 20 of each agent are kept, so an iteration is
  read with its own plan (the last one before its proposals) and its own conclusions, however late its check runs;
- **consumption**: an agent whose LLM answer (any node but `tool_calling`, where proposing a molecule again is not
  using its result) uses a result the memory holds as unreliable (often its own result, which
  GAIED shows it without any warning) is asked to reassess what it concluded from it.

Four functions, in this priority:

| Function | Input | Rule (deterministic unless stated) | Output |
|---|---|---|---|
| monitor | S1 value | data quality from the domain (e.g. optimization not converged) | diagnosis; value left out; authors of claims resting on it asked to reassess |
| | S1 value | anomalous value: modified z-score \|0.6745 (x - median) / MAD\| >= 3.5 against the last 200 reliable values (Iglewicz and Hoaglin), after 8 values | diagnosis (hypothesis); value left out until confirmed |
| | S1 failure | cause confirmed by the domain's deterministic check (RDKit cannot read the SMILES) | explanation |
| | S1 failure | 2 entities with a feature failed with the same class, more failures than successes | diagnosis; guidance to every agent (avoid the feature); explanation by the LLM |
| | S2 episode | the agent's last 3 scored iterations each worse than the one before | diagnosis (moving away from the goal) |
| | S2 claim | a statement citing an unreliable observation | diagnosis; guidance to its author |
| | provenance | an agent's LLM answer uses an unreliable result | diagnosis referring to the LLM call; guidance to the agent |
| judge | S2 claim | the verdict (LLM gives the form, code decides) | verdict; guidance to the author when contradicted |
| | S2 episode | assessment of the guidance, facts and procedures that informed the episode (`INFORMED_BY`): applied (no proposal of what it warns against; no restated or re-cited statement), effective (no new failure of the class, no recomputation) | assessment |
| | S2 episode + provenance | goal drift: the LLM reads the agent's plan and conclusions (from Flowcept) against the goal; kept only when the sentence it quotes is in the agent's text | diagnosis (hypothesis) referring to the LLM calls; guidance to the agent; the reminder assessed on the next iteration |
| consolidate | judgments | promotion with k results (section 4); retraction | fact, procedure (LLM draft), retraction; every agent told of a withdrawal |
| prescribe | all of the above | guidance only where an agent can act, each with a machine-checkable expectation | S5 |
| advise | S2 episode | an agent has not improved its best result for `PGMEM_ADVICE_STAGNATION` iterations (3) | strategy advice to that agent (LLM, checked by code) |
| | S1 value | every `PGMEM_ADVICE_EVERY` new reliable results (12), once the team has `PGMEM_ADVICE_MIN_RESULTS` (8) | strategy advice to every agent (LLM, checked by code) |

**Strategy advice.** The other functions only correct; this one tries to improve the results. It is not run on every
event, only when an agent stagnates or when enough new results have arrived. Code assembles the evidence from the
analysis agent's indexes (the team's reliable values on candidates, their mean by feature with the failures, the
features not tried yet, the best entities, the established knowledge, the agent's recent iterations, the advice
already given) and the LLM (`ADVISE_STRATEGY`) recommends at most three changes: explore a new direction, abandon a
direction whose results stay poor, refine around the best entities, with example entities. Code then keeps only what
the numbers allow: a known action and features of the domain's vocabulary; example entities that are well-formed
candidates not computed yet; a direction to abandon with at least two results below the team's mean; no direction to
explore or refine that an established failure boundary rules out, or that has k results below the team's mean;
refining needs results to refine. Every recommendation, kept or rejected with its reason, is written in a diagnosis
(S3, problem type `strategy`); each kept one becomes guidance (S5, epistemic status hypothesis) whose message states
the data it rests on. It is assessed on the next iteration it informs: applied when the agent proposed an entity with a
recommended feature or a recommended entity (or none with an abandoned feature); effective when it broke the
stagnation (a new best for that agent) or, for advice to the team, when the iteration's results were above the
team's mean at the time of the advice. The same recommendation (same addressee, action and features) is never
created twice: once every agent that received it has been assessed on it, it is delivered again as a reminder
("REMINDER (given n times, still relevant): ..."), in a new round assessed on its own; before that, it is left as
it is (the agents have not had their chance to follow it yet).

Scaling: each event costs O(1) Redis operations (counters and sets per feature and failure class, an index of the
first reliable value per entity, sufficient statistics per feature, a bounded window of values, the latest plan and
conclusions per agent, an inbox per agent); no rule scans a space (strategy advice reads the value index, but only when it is due). The LLM interprets (claim
forms, explanations, procedure drafts, the goal check) and proposes strategy advice, which code checks; its tasks go to a queue deduplicated by key and served only when no
event waits, so its cost grows with the number of distinct patterns, statements and episodes, never with the number of
events, and a slow or unavailable LLM never delays a deterministic finding. A goal check waits up to two minutes for
the provenance of its iteration, then is skipped (counted). Events are acknowledged once processed (Redis consumer
groups, idempotent handlers); a failed event stays pending and is retried.

## Domain

The memory core (`pgmem/`) contains no chemistry: no RDKit, SMILES, functional group, unit or xTB error message.
Everything it must know about a science goes through `pgmem/domain.py`, chosen by `PGMEM_DOMAIN` (a module with a
`DOMAIN` object):

| Part | What the domain provides | Used by |
|---|---|---|
| identity | `canonical`, `valid`, `entities_in(text)`, `seed_of(agent)` | entity nodes, exact keys, the lock, queries |
| features | `features(x)`, `feature_names` (closed vocabulary) | feature nodes, the graph channel, failure boundaries, procedures, feature effects |
| measurement | `quantity`, `unit`, `value_tolerance`, `comparison_margin`, `data_quality_issues` | observations, verdicts, unreliable results |
| failures | `failure_class(message)`, `invalid_class`, `confirm_cause` | failed observations, confirmed causes, assessments |
| provenance | `computation` (Flowcept activity), `entity_of(record)` | the activity of each observation's task reference; the evaluation's reading of Flowcept records |
| words | `workflow`, `entity(ies)`, `notation`, `feature`, `with_feature(f)`, `default_goal` | the analysis agent's prompts, messages, the agents' KNOWLEDGE block |

Without `PGMEM_DOMAIN`, the base `Domain` is used: entities are opaque identifiers without features. Results,
failures, the lock, episodes, statements, verdicts of the value, bound and comparison forms, retrieval (BM25,
semantic, graph by entity), the provenance rules and goal drift all still work; only the feature-based parts
(feature nodes, failure boundaries per feature, feature effects) stay empty. `tests/test_generic_domain.py` runs the
core with a second, non-chemical domain (alloy compositions, features = elements) and with the base domain, and
checks that neither loads RDKit nor the chemistry domain.

GAIED's instance is `domains/chemistry.py` (molecules in SMILES read by RDKit, 13 specific functional groups of a
SMARTS vocabulary as features, the failure classes of the xTB pipeline, ionization energy in eV, convergence of the
geometry optimization as data quality). `docker/docker-compose.yml` and the evaluation set
`PGMEM_DOMAIN=domains.chemistry`.

## Integration in the GAIED workflow

| Node | Memory |
|---|---|
| `plan`, `critique`, `update` | the routed sections and guidance in the prompt (`context(node)`) |
| `tool_calling` | the team's computed and failed entities (`explored`); the `query_memory` tool; proposals recorded with what S1 held |
| `simulate` | an existing value reused, or the per-entity lock; then one observation (S1) ABOUT its entity |
| `conclude` | a `KNOWLEDGE` block asked for; the iteration's episode (S2), `INFORMED_BY` what the agent had received and `RAN` its observations; its lessons (S2), `STATED_IN` it, with their status and the results they cite (origin llm) |

The agents never touch the graph: the code creates nodes and edges. The lock: before computing an entity an agent
takes `lock:{entity}` (Redis `SET NX`, expiring after `PGMEM_CLAIM_TTL_S`); another agent asking for the same entity
waits for the stored value or failure. Changes to the original GAIED code are minimal and marked: `[pgmem]`,
`[provenance-fix]` (the xTB task is recorded from the agent process, with the same task id as its observation),
`[gaied-docker ...]`.

### Goal

Each memory keeps the campaign goal as a text (`goal`, `pgmem/goal.py`), written by the first process that starts
when the memory has none (`PGMEM_GOAL`, else the domain's `default_goal`), or set by a human before the campaign. What
"better" means is defined in one place, `goal.score` (the campaign maximizes the measured quantity). The goal starts
the analysis agent's interpretation prompts (explanations, procedures) and the agents are checked against it (goal
drift, section 7). The agents keep receiving their goal from GAIED's own prompt in every condition, so the memory
conditions add no information about the task that `off` lacks.

The goal also says what counts as a molecule (`domains/chemistry.py`, `CANDIDATE_RULE`): neutral, closed-shell
molecules in one piece with at least `GOAL_MIN_HEAVY_ATOMS` (3) heavy atoms. Without it, the agents of the v4 series
maximized the ionization energy with isolated atoms and very small species ([He] 34 eV, [Ne] 32 eV, H2O, CH4, HF).
The rule is written in GAIED's `plan` and `update` prompts, enforced by GAIED's tool before any computation (a
non-candidate is refused with the reason, in every condition, and is not computed; marked `[goal]`), part of the
domain's `default_goal`, and applied by the evaluation's quality measures.

## 8. Redis keys

Namespace `pgmem:{ns}` (one per experiment):

```
{S}:n:{id}, {S}:idx, {S}:key:{key}, {S}:topic     nodes, index, exact keys and topic of each space S1..S5
graph:edge:{id}, graph:out:{node}, graph:in:{node}, graph:edgekey, graph:edges, graph:entities
S5:inbox:{agent|*}, S5:cursor:{agent}             guidance inboxes (dated by delivery) and what each agent has read
S5:round                                          how many times each guidance was delivered again (reminders)
delivered:{id}                                    deliveries of guidance, facts and procedures (agent -> time)
lock:{entity}                                     per-entity lock
goal, ops, emb                                    campaign goal; operational events (retrievals, waits); embeddings
analyzer:...                                      the analysis agent's working state: value index, feature
                                                  statistics, failure and success sets per feature, flags, window,
                                                  scopes of statements, LLM task queue, statistics
```

## 9. Positioning

- Against Magnolia [5]: tiers with promotion, but promotion is decided by code against measurements, during the
  campaign, for several agents at once, and consolidated knowledge can be withdrawn by later evidence.
- Against Liu et al. [7]: the same separation of facts (including failure boundaries as guardrails) and procedures,
  with an explicit, deterministic weighing of evidence and the provenance of each fact down to the workflow's tasks.
- Against Mnemo [3]: differentiated spaces, routing by task and a judgment layer, applied to a running multi-agent
  workflow rather than to one researcher's assistant.
- Against provenance analysis (Flowcept's agent, PROV-AGENT, Chimbuko and prescriptive provenance [9]): provenance is
  not only queried or monitored; it grounds a memory the agents use, and the analysis agent's findings are written back
  as judgments and guidance whose effect is itself measured.

## 10. Limitations

- Verdicts cover four forms of statement and depend on the LLM's reading of a statement into one of them.
- Consolidation covers two kinds of generalization (feature effects, failure boundaries); features come from the
  domain's closed vocabulary.
- An anomalous value is a hypothesis: a genuine extreme value is left out of verdicts and consolidation until
  confirmed, and the agents cannot recompute an entity to confirm it (the lock and reuse return the stored value).
- Assessments are judged once per item, agent and delivery round, on the next episode it informs; "applied" is
  visible behaviour.
- A drift neither written nor visible in the results is not detected; with the LLM off only the numeric rule runs.
- Strategy advice is an LLM's hypothesis: the checks only reject advice the numbers contradict, they do not prove that
  a kept recommendation is good; its effect is measured by its assessments and the `full_no_advice` ablation.
- The candidate rule is a fixed chemical criterion (charge, unpaired electrons, fragments, heavy atoms); it does not
  judge whether a molecule is stable or synthesizable.
- Memories of earlier versions of `pgmem` are not converted: every experiment uses a new namespace.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `PGMEM_MODE` | `off` | `off` (original GAIED), `basic` (observations shared and the lock: a plain shared cache), `full` (the five spaces and the analysis agent) |
| `PGMEM_NAMESPACE` | `default` | memory namespace (a new one per experiment) |
| `PGMEM_DOMAIN` | unset (compose and evaluation: `domains.chemistry`) | the module of the domain (`pgmem/domain.py`) |
| `PGMEM_GOAL` | the domain's `default_goal` | the campaign goal, written in the memory if it has none |
| `PGMEM_PROMOTION_K` | `3` | independent results needed to promote a generalization to S4 |
| `PGMEM_GUIDANCE`, `PGMEM_GATING`, `PGMEM_GOAL_CHECK`, `PGMEM_ADVICE` | `1` | components the evaluation's ablations switch off: the analysis agent's guidance (S5), reliability-gated retrieval, the goal check, strategy advice |
| `PGMEM_ADVICE_STAGNATION`, `PGMEM_ADVICE_EVERY`, `PGMEM_ADVICE_MIN_RESULTS` | `3`, `12`, `8` | strategy advice: iterations of an agent without a new best; new reliable results between two reviews of the team (0: none); results of the team before any advice |
| `GOAL_MIN_HEAVY_ATOMS` | `3` | the smallest molecule the campaign counts as a candidate |
| `NO_IMPROVEMENT_TOLERANCE` | `3` | GAIED's stop after that many iterations without improvement (`none`: off; the evaluation's setting) |
| `PGMEM_EMBED_MODEL`, `OLLAMA_URL` | `nomic-embed-text`, `http://localhost:11434` | embedding model of the semantic channel |
| `FLOWCEPT_SETTINGS_PATH` | | Flowcept settings; the analysis agent reads the provenance when they publish online |
| `PGMEM_FAULTS`, `PGMEM_FAULTS_LOG` | unset | fault injection (`evaluation/faults.py`) and its ground-truth log |
| `TOOL_CALL_RETRIES` | `3` | retries when the LLM gives no tool call |
| `LLM_PROVIDER`, `LLM_MODEL`, `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_RPM`, `LLM_RPD`, `LLM_SEED` | | the model (`docker/local_llm.py`); `LLM_PROVIDER=scripted` for tests |

## Running

From `GAIED/docker` (see `INSTALLATION.md`):

```bash
docker compose up -d redis
# analysis agent, in the background
docker compose --profile analysis run -d --rm --no-deps --name pgmem-analyzer -e PGMEM_NAMESPACE=run1 analyzer
# campaign
docker compose run --rm --no-deps -e PGMEM_MODE=full -e PGMEM_NAMESPACE=run1 -e "SEEDS=CNC(N)=O,CNC(N)=O" -e MAX_ITERATIONS=3 gaied
# what the memory holds
docker compose run --rm --no-deps -e PGMEM_NAMESPACE=run1 gaied python -m pgmem.show
docker stop pgmem-analyzer
```

With a model served by Ollama on the host, add `-e OLLAMA_URL=http://host.docker.internal:11434
-e OLLAMA_MODEL=<model> -e LLM_MODEL=<model> -e PGMEM_EMBED_MODEL=<embedding model>`. For a quick check without a
model, add `-e LLM_PROVIDER=scripted -e OLLAMA_MODEL=scripted -e SCRIPTED_DELAY_S=2`.

## Tests

Redis required (`REDIS_HOST`, `REDIS_PORT`):

```bash
python tests/test_graph.py              # the graph: edges, traversal across spaces, invariants, deletion
python tests/test_pgmem.py              # spaces, routing, verdicts, consolidation, analysis agent (scripted LLM, no xTB)
python tests/test_generic_domain.py     # the core with a non-chemical domain and with no domain at all
python tests/test_pgmem_agent_loop.py   # GAIED's real agents and LangGraph loop with the analysis agent
python tests/test_pgmem_flowcept.py     # Flowcept's online channel, as the analysis agent receives it
python tests/test_coverage.py           # the coverage scenarios end to end: agents, Flowcept online, analysis agent
python tests/test_strategy.py           # the campaign's candidates and the strategy advice (LLM checked by code)
```

References: [3] Mnemo (Cuadros et al., 2026); [4] CASCADE; [5] Magnolia; [7] Liu et al., lifelong materials agents;
[9] Pouchard et al., prescriptive provenance for streaming analysis of workflows at scale (Chimbuko); Souza et al.,
LLM agents for interactive workflow provenance (SC Workshops 2025) and PROV-AGENT (e-Science 2025); Iglewicz and
Hoaglin, How to detect and handle outliers (1993); Huang et al., Automated hypothesis validation with agentic
sequential falsifications (POPPER, ICML 2025). Numbers follow the paper's bibliography.

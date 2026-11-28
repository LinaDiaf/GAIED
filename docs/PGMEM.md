# pgmem: a provenance-grounded graph memory and analysis agent for GAIED

`pgmem` gives GAIED's scientific agents a shared, persistent memory, and adds an independent analysis agent that
reads that memory and Flowcept's provenance, detects problems and sends guidance. The memory is a **property graph**
in Redis: its nodes are typed entries (M1-M4) and the domain's entities, and every relation between nodes is a typed
edge. Provenance stays in Flowcept: the memory refers to it, it never copies it. Each kind of information is a
**topic**, physically separate in Redis and written by one producer only (see [Topics](#topics-legitimacy-and-physical-separation)).

```
            Flowcept (execution provenance)                  Redis
   tasks, LLM calls, LangGraph nodes  <── ProvRef ──  ┌──────────────── memory graph ─────────────────┐
          │ (online channel / JSONL)                  │  nodes: M1 result   M2 attempt/failure/diag.  │
          ▼                                           │         M3 knowledge  M4 procedure            │
   ┌────────────────┐   topic streams (subscribed)    │         mol:<SMILES>  motif:<name>  g:<guid.> │
   │ analysis agent │ ◄────────────────────────────── │  edges: ABOUT HAS_MOTIF PART_OF SUPPORTED_BY  │
   │  rules, graph  │ ──── diagnoses, procedures, ──► │         CONTRADICTED_BY EXPLAINS DIAGNOSED_FROM│
   │  traversal,    │      verdicts, edges, guidance  │         DERIVED_FROM JUSTIFIED_BY APPLIES     │
   │  verification  │                                 │         APPLIED_IN                            │
   └────────────────┘                                 └───────▲──────────────────────────┬────────────┘
                                                              │ writes (API)             │ hybrid retrieval
                                              ┌───────────────┴──────────────────────────▼────────────┐
                                              │ scientific agents (LangGraph): plan, tool_calling      │
                                              │ (query_memory), simulate (lock), conclude, critique    │
                                              └────────────────────────────────────────────────────────┘
```

## Components

| Module | Role |
|---|---|
| `pgmem/schema.py` | the nodes: entries M1-M4, guidance, ProvRef; epistemic status |
| `pgmem/graph.py` | the relations: `GraphStore`, vocabulary, families, traversal |
| `pgmem/topics.py` | the topics: what each holds, its only producer, its nature and lifecycle; event routing |
| `pgmem/store.py` | `MemoryStore`: one key family and one stream per topic; entities, verdicts, guidance, export |
| `pgmem/acl.py` | Redis ACL users that make the separation physical (one per producer) |
| `pgmem/domain.py`, `pgmem/chem.py` | the domain interface and its chemistry instance (molecules, motifs, similarity) |
| `pgmem/retrieval.py`, `pgmem/embeddings.py` | hybrid retrieval (BM25, embeddings, Tanimoto, graph; RRF) and completion |
| `pgmem/verification.py` | verdicts of statements against the results |
| `pgmem/dedup.py` | paraphrased statements: deterministic guards, then the similarity of their embeddings |
| `pgmem/agent_client.py` | what an agent does with the memory at each point of its workflow; the per-molecule lock |
| `pgmem/analyzer.py`, `pgmem/llm.py` | the analysis agent and its prompts |
| `pgmem/provenance.py` | adapter to Flowcept (JSONL files, online channel) |
| `pgmem/faults.py` | fault injection for the controlled evaluation |
| `pgmem/show.py`, `pgmem/collect.py` | print a memory; zip a namespace's memory, events, provenance and reports |
| `pgmem/goal.py` | the campaign goal, what "better" means for a result, the quote check; read or set the goal |

## Nodes

An entry holds only what describes it; an id of another node is never a field of an entry.

| Node | Types | Holds |
|---|---|---|
| M1 | `result` | molecule, quantity, value, unit, conditions (including convergence), spelling used, Flowcept task |
| M2 | `attempt` | one agent iteration: proposals and their time, reused results, improved or not, best before and after |
| | `failure` | failed computation: failure class, error message |
| | `diagnosis` | the analysis agent's reading of a problem: rule, problem type, epistemic status, context |
| M3 | `knowledge` | statement, scope, epistemic status, uncertainty |
| M4 | `procedure` | trigger, preconditions, actions, expected outcome, limitations, failure class and motif it is for |
| `mol:<canonical SMILES>` | entity | identity only; created with its `HAS_MOTIF` edges |
| `motif:<name>` | entity | one name of the closed vocabulary (`chem.FEATURES`, generic groups left out) |
| `g:<id>` | guidance | message, target agent (or `*`), problem type, epistemic status, machine-checkable part, delivery log |

Provenance references (`prov_refs`: task, workflow, campaign) stay in the entries: they are external identifiers,
not nodes. Problem types of diagnoses: `technical_failure`, `data_quality`, `workflow`, `scientific_contradiction`.

## Relations

Directed, typed edges; each records `created_by` and its `origin`: `deterministic` (code: RDKit, Flowcept
references, a rule, a numerical check) or `llm` (an agent citing its evidence, an explanation, a justification
proposed by the analysis agent's LLM).

| Family | Relation | Source → target |
|---|---|---|
| evidence | `SUPPORTED_BY` | statement or diagnosis → result or failure that supports it |
| | `CONTRADICTED_BY` | statement → result that contradicts it |
| dependency | `DIAGNOSED_FROM` | diagnosis → what it is based on |
| | `DERIVED_FROM` | procedure → failures it was derived from |
| | `JUSTIFIED_BY` | procedure → knowledge that justifies it |
| | `APPLIES` | guidance → procedure or diagnosis it applies |
| association | `ABOUT` | entry → molecule or motif |
| | `HAS_MOTIF` | molecule → motif |
| | `PART_OF` | result or failure → the attempt that produced it |
| | `EXPLAINS` | statement or diagnosis → what it proposes to explain |
| | `APPLIED_IN` | guidance → the attempt in which it was judged (`applied`, `effective`) |

What rests on a node is found by following **impact** edges backwards: the dependency relations and
`SUPPORTED_BY` (a statement rests on what supports it). `CONTRADICTED_BY` and the association relations are never
propagated: a result that contradicts a statement is not something the statement rests on.

Only deterministic evidence counts in a verdict; evidence of origin `llm` is shown as cited by the author.

## Topics: legitimacy and physical separation

The four layers say what a piece of information is about; they mixed information of different legitimacy (M2 held
a failure observed by the code, an agent's account of its iteration and the analysis agent's interpretation; M3
holds statements generated by an LLM). Each kind is therefore a **topic** (`pgmem/topics.py`): its own keys and its
own Redis Stream, written by one producer only, with one rule of life. The layers stay the vocabulary of the
memory: reading M2 reads three topics, and a reader that needs one kind reads its topic only.

| Topic | Layer | Holds | Only producer | Nature | Lifecycle |
|---|---|---|---|---|---|
| `results` | M1 | measured values | agent (code) | fact | append-only, never changed |
| `failures` | M2 | failed computations | agent (code) | fact | append-only, never changed |
| `attempts` | M2 | an agent's iterations and proposals | agent | account | append-only |
| `claims` | M3 | the agents' statements | agent (LLM) | statement | the verdict is computed apart |
| `diagnoses` | M2 | readings of a problem | analysis agent | interpretation | one per rule and key |
| `procedures` | M4 | reusable procedures | analysis agent | instruction | one per failure class and motif |
| `guidance` | | messages to the agents | analysis agent | instruction | one per request; delivered again while not applied or not effective |
| `verdicts` | | verdicts of claims and diagnoses | analysis agent | computed check | recomputed on new results |
| `campaign` | | the campaign goal | human | mandate | set before the campaign |
| `activity` | | deliveries, reuse, waits, retrievals | agent | account | append-only |

"Agent" is the code of a scientific agent: a result or a failure is written by the code from the computation's
output, never by its LLM. Shared structure, written by both: the graph of relations (`graph`), the embedding cache
(`cache`), short locks (`lock`); agents only: the per-molecule computation lock (`compute`); analysis agent only:
its own state (`analyzer`).

**Subscriptions.** Each topic's stream carries one message per write (an agent announces an entry once it has
linked it, so that a reader finds it with its relations). The analysis agent has a consumer group on `results`,
`failures`, `attempts` and `claims` only, and reads them in time order; it never receives the agents' activity as
events. The scientific agents read `results`, `failures`, `claims` with their verdicts, `procedures` and the
`guidance` addressed to them.

**Facts are never rewritten.** An entry is written once (`SET NX`); a duplicate (the same measurement again) is a
merge recorded beside it (`{topic}:merges:{id}`: the new Flowcept references, who, when). Guidance is not changed
by its delivery: the delivery is the agent's record, in `activity`.

**Enforcement, twice.** In code, `MemoryStore.publish(entry, producer)`, `emit`, `add_guidance` and
`set_verification` refuse a producer that is not the topic's own (`PermissionError`). In Redis, `pgmem/acl.py`
creates one ACL user per producer, which reads the whole memory but writes only its own key families: Redis itself
refuses any other write (`NoPermissionError`), whatever the code does. The analysis agent may only run its consumer
groups (`XREADGROUP`, `XACK`, `XAUTOCLAIM`, `XGROUP`, `XINFO`) on the other topics' streams, never `XADD` to them.

```bash
# once, as Redis's default user (passwords in the environment, never in a file of the repository)
PGMEM_ACL_AGENT_PASSWORD=... PGMEM_ACL_ANALYZER_PASSWORD=... PGMEM_ACL_HUMAN_PASSWORD=... python -m pgmem.acl setup
python -m pgmem.acl show
# then each process connects as its user
PGMEM_REDIS_USER=pgmem-agent    PGMEM_REDIS_PASSWORD=...   (GAIED's agents)
PGMEM_REDIS_USER=pgmem-analyzer PGMEM_REDIS_PASSWORD=...   (python -m pgmem.analyzer)
PGMEM_REDIS_USER=pgmem-human    PGMEM_REDIS_PASSWORD=...   (python -m pgmem.goal set "...")
```

Without these variables a process uses Redis's default user (the separation is then checked by the code only). With
them, the goal must be set by the human before the campaign: the agents and the analysis agent can only read it.
Redis keeps ACL users in memory unless it runs with an ACL file: run `setup` again after a restart. Flowcept, Academy
and Parsl keep using the default user.

### Redis keys

Namespace `pgmem:{ns}` (one per experiment):

```
{topic}:e:{id}                      an entry of an entry topic (results, failures, attempts, claims, diagnoses,
                                    procedures), written once; its id names its topic: m2:failures:3fa2...
{topic}:merges:{id}                 duplicates merged into it (Flowcept references added, by whom, when)
{topic}:index, {topic}:key:{key}    ids of the topic by time; ids with that exact key (molecule, agent, rule key)
{topic}:log                         the topic's stream (one message per write; consumer groups of the analysis agent)
guidance:e:{id}, guidance:index     guidance and its index
guidance:identity                   what a guidance asks and to whom -> its id (one guidance per request)
guidance:rounds:{gid}               its current delivery round per agent; guidance:reminders:{gid}: why it was resent
verdicts:records                    verdict records of claims and diagnoses, by entry id
campaign:goal                       the campaign goal
activity:delivered:{gid}            deliveries of a guidance (agent, node, time, round)
activity:log                        reuse, waits, retrievals (context, memory_query), deliveries
graph:edge:{id}, graph:out:{node}, graph:in:{node}, graph:edgekey, graph:edges, graph:entities
                                    the relations (an edge as JSON, the edges leaving / entering a node,
                                    "source|type|target|origin" -> edge id, all edges by time, entity nodes)
cache:emb                           embeddings of entries
compute:{molecule}                  per-molecule computation lock; lock:{name}: short locks of the store
analyzer:...                        the analysis agent's state (LLM task queue, rules fired, processed messages, stats)
```

Edge creation and deletion run as Lua scripts: the edge, both indexes and the duplicate index change together. An
entry and its stream message are written in one transaction (`MULTI`/`EXEC`).

### GraphStore API

```python
g = store.graph
g.add(source, target, relation, created_by, origin="deterministic", **props) -> (edge_id, created)
g.remove(edge_id); g.get(edge_id); g.find(source, relation, target, origin)
g.outgoing(node, types=None); g.incoming(node, types=None); g.neighbors(node, "out" | "in" | "both", types)
g.traverse(start, direction, types, max_depth=2, max_nodes=50) -> [Reach(node, depth, path)]
g.dependents(node, max_depth=3)          # what rests on a node (IMPACT edges backwards)
store.link(...)                          # g.add through the store; store.molecule(smiles), store.motif(name)
```

Unknown relations, node types that a relation does not allow, missing nodes and unknown origins are refused;
an edge already there is returned instead of a duplicate.

## Redundancy

**Statements (claims).** An exact restatement (same text, case and spacing aside) is merged into the existing
statement, as before. A paraphrase is merged too (`pgmem/dedup.py`), in two steps. Deterministic guards first, all
required: the same epistemic status, the same molecules (named or cited), the same motifs, the same numbers, the
same negation, the same direction words (higher / lower...), and for a comparison each side matched with the same
side ("A higher than B" is not "B higher than A"). Then the similarity of their embeddings (the semantic channel's
model) at least `PGMEM_CLAIM_SIMILARITY` (0.9); for a comparison, the whole text and each side. Candidates are the
statements about the same molecules (through the graph), or the 200 most recent when it names none. The merge
records the paraphrase, its author and the similarity in the statement's history; the statement and its verdict
do not change, and the new citations become evidence edges of the existing statement. Without an embedding model
only exact restatements are merged. `PGMEM_CLAIM_DEDUP=false` switches paraphrase detection off.

**Guidance.** One guidance per request: the same target, problem type and machine-checkable part (molecules or
motif to avoid, failure class), or the same text when it has none. When the problem occurs again, no second
guidance is created: the existing one is delivered again. A guidance is delivered in rounds, per agent:

| Situation | What happens |
|---|---|
| delivered, not yet judged (no proposals since) | nothing: the agent has not had its chance yet; it is not stacked twice |
| judged applied and effective | nothing |
| judged not applied, or not effective | a reminder: the next round opens for that agent |
| the problem occurs again after it was judged | a reminder |

A reminder is recorded (`guidance:reminders:{gid}`: agent, round, reason) and delivered with its lead:
"REMINDER (delivery 2, not applied): ...". Each round is judged on its own (`APPLIED_IN` with `round`). There is no
limit to the number of rounds: guidance delivered many times without effect is itself a finding (what the agent
ignores). Measured: `guidance_reminders`, `guidance_applied_after_reminder`, `statements_paraphrases_merged`.

## Reliability: two axes

1. **Epistemic status**, declared by the author of a statement (agents and the analysis agent alike):
   `observation` (what was seen), `hypothesis` (what is supposed), `explanation` (a proposed cause).
2. **Verdict**, computed by code and never declared (`pgmem/verification.py`): `supported`, `contradicted`,
   `inconclusive`. The LLM only puts a statement in one of four checkable forms; the check is deterministic on the
   results without a data-quality problem:

| Form | Example | Check |
|---|---|---|
| value | "the IE of X is about v" | \|IE(X) - v\| <= 0.05 eV |
| bound | "the IE of X is above v" | IE(X) > v (or < v) |
| comparison | "X has a higher IE than Y" | IE(X) - IE(Y), undecided within 0.01 eV |
| motif effect | "a nitrile increases the IE" | mean with vs without the motif, Welch's \|t\| >= 2, 2 results per group |

A statement that fits no form, a missing or unreliable result, or no clear difference gives `inconclusive`; missing
evidence never gives `contradicted`. A verdict says whether the team's current results agree, not whether a
statement is true. It is kept apart (with its history), its results are recorded as deterministic evidence edges,
and both are recomputed when a new result falls in the statement's scope. A diagnosis whose cause RDKit confirms (the
SMILES cannot be read) is an `explanation` with a `supported` verdict.

An entry is never rewritten: a contradicted statement keeps its text and status; the verdict and the edges say what
the evidence shows.

## Retrieval

A query is the current task: its text, the molecules it is about (named in the text, the agent's seed and recent
proposals) and the failure classes the agent met recently. Four channels rank the candidates of a category, each on
its own (`PGMEM_CHANNELS`), and Reciprocal Rank Fusion combines the rankings (score = sum of 1 / (60 + rank)): no
weights to tune.

| Channel | Finds |
|---|---|
| `bm25` | exact words: SMILES, error classes, names |
| `semantic` | the same meaning in other words, on M2-M4 (Ollama embeddings, `PGMEM_EMBED_MODEL`, cached) |
| `chem` | similar molecules (Tanimoto of Morgan fingerprints), even without a shared motif |
| `graph` | entries ABOUT a task molecule (distance 1), ABOUT one of its motifs (2), ABOUT another molecule with one of its motifs (3) |

Only `chem` and the motif nodes are specific to chemistry (`pgmem/domain.py`); another domain replaces them.

Retrieval is followed by **completion**: each entry is shown with its direct neighbors (a result with its
data-quality warning, a failure with its proposed explanation, a statement with its verdict and evidence, a
procedure with where it comes from and what its applications gave).

A procedure is shown when it applies: for a motif, when the task's molecules carry it or resemble (Tanimoto >= 0.4)
the molecules it was derived from; for a failure class on any molecule, when the agent met that class recently.

Agents access the memory in two ways, both logged (`context` and `memory_query` events of the `activity` topic, with the rank each channel
gave): scheduled sections at `plan`, `critique` and `update`; and the `query_memory` tool at experiment selection
(`PGMEM_ON_DEMAND`, at most `PGMEM_MEMORY_QUERIES` rounds).

## Integration in the GAIED workflow

| Node | Memory |
|---|---|
| `plan`, `critique`, `update` | memory sections and guidance in the prompt (`context`) |
| `tool_calling` | team's measured and failed molecules (`explored`); `query_memory` tool; proposals recorded |
| `simulate` | existing result reused, or the per-molecule lock; result (M1 ABOUT its molecule) or failure (M2) |
| `conclude` | a `KNOWLEDGE` block asked for: statements (M3) with their status, the molecules they cite (evidence edges of origin `llm`) and what they explain; the iteration's attempt (M2), which its results and failures are `PART_OF` |

### Goal

Each memory keeps the campaign goal as a text (`goal`, `pgmem/goal.py`), written by the first agent or analysis
agent that starts when the memory has none (`PGMEM_GOAL`), or set by a human before the campaign
(`python -m pgmem.goal set "..."`). The goal is fixed for a campaign. What "better" means for a result is defined
in one place, `goal.score` (the campaign maximizes the measured quantity): the attempt's `best_before`,
`best_after` and `improved` (M2), the best results shown to the agents and to the advice prompt, and the scores of
the moving-away rule all go through it, so another objective changes that function only.

The goal is for the analysis agent:

- it starts the prompts of its explanations, procedures and advice (`EXPLAIN_FAILURES`, `DRAFT_PROCEDURE`,
  `SUGGEST_DIRECTION`), so that they serve it; not the extraction of a claim's form, which does not need it;
- the agents are checked against it (goal drift, in the rules below).

The agents do not receive it from the memory: they keep receiving their goal from GAIED's own prompt ("Look for
molecules with high ionization energy"), in every condition, so the memory conditions add no information about the
task that `off` lacks. `PGMEM_GOAL` must therefore describe the same goal as that prompt. Each attempt (M2) keeps
excerpts of the iteration's plan and conclusions (1500 characters each).

Goal drift is judged in two steps, on two kinds of evidence:

| Step | Evidence | By | Finding |
|---|---|---|---|
| results moving away from the goal | the scores of the agent's own new results: each of its last 3 iterations worse than the one before | code | diagnosis `moving_away_from_goal` (observation) |
| goal drift | the iteration's plan and conclusions read against the goal (with the observation above, if any) | LLM, every iteration | diagnosis `goal_drift` (hypothesis) and the goal recalled to the agent |

The first step sees what happened, not why: results can move away from the goal because the agent stopped pursuing
it, or because it pursues it with a wrong idea (a wrong chemical hypothesis is not drift; it is what the other rules
and the advice address). The second step sees what the agent says it pursues, for any goal (another direction,
another target, a constraint ignored), but it is an LLM judging an LLM: the drift it reports is kept only when the
sentence it quotes is in the agent's own text, compared once case, markup, punctuation and spacing are set aside (a
quote cut with "..." matches part by part, in order). No similarity threshold: embeddings place "lower the IE" and
"raise the IE" close together, which is the very difference the check must keep. A reported drift whose quote is not
found is counted (`goal_drift_unquoted`), not kept. A goal reminder is judged on the agent's next iteration: applied
when that iteration no longer drifts, effective when its results score better than those of the iteration that
drifted. Limits: a drift neither written nor visible in the results is not detected; with the LLM switched off only
the first step runs.

The agents never touch the graph: the code creates the nodes and edges. The lock: before computing a molecule an
agent takes `claim:{molecule}` (Redis `SET NX`, expiring after `PGMEM_CLAIM_TTL_S`); another agent asking for the
same molecule waits for the stored result or failure.

## Analysis agent

A separate process reading the streams of the topics it subscribes to (`results`, `failures`, `attempts`,
`claims`) and Flowcept's records; it writes only its own topics (`diagnoses`, `procedures`, `guidance`,
`verdicts`) and relations. It reads and writes the graph directly, rule
by rule (deterministic first; the LLM to put a statement in a checkable form, propose an explanation, draft a
procedure or advise a change of direction). It never rewrites an entry.

| Event (topic) | Rule | Graph use | Writes |
|---|---|---|---|
| result (`results`) | redundant computation | memory and provenance tasks of the molecule | diagnosis; guidance |
| | data quality | `dependents()`: what rests on the result, up to `PGMEM_ANALYSIS_DEPTH`, through which relations | diagnosis with the impact report; guidance naming direct and indirect dependents |
| | verdicts in scope | statements whose claim the result enters | verdicts, evidence edges; on a new contradiction, as below |
| failure (`failures`) | repeated failure of a molecule | | diagnosis (explanation with a supported verdict when RDKit confirms the cause); guidance |
| | recurring failures | failure → molecule → motif → other molecules → their failures; the motif that fails most among the molecules computed with it, else the class on any molecule | diagnosis ABOUT the motif; proposed explanation (`EXPLAINS`, origin `llm`); guidance; a procedure for the class and motif (`DERIVED_FROM` the failures, `JUSTIFIED_BY` statements about the motif that the LLM names among those shown) |
| | existing procedure | | guidance applying it (`APPLIES`) to the agent, once |
| knowledge (`claims`) | statement on an unreliable result | its `SUPPORTED_BY` edges | diagnosis; guidance to its author |
| | verdict | | verdict; when contradicted: diagnosis with what rests on it, guidance to its author, and to every agent when procedures rest on it |
| proposals (`attempts`) | repeated proposals | | diagnosis; guidance to the agent |
| attempt (`attempts`) | guidance judgement | the attempt's `PART_OF` results and failures | `APPLIED_IN` edge per delivery round: applied (none of the molecules or motif warned against proposed), effective (none recomputed, no new failure of the class); not applied or not effective: delivered again as a reminder |
| | procedure no longer effective | the procedure's applications; its `JUSTIFIED_BY` statements | diagnosis; guidance to every agent naming the statements it rests on |
| | results moving away from the goal | the scores of the agent's last 3 iterations | diagnosis (observation) |
| | goal drift (LLM task, every iteration) | the attempt's plan and conclusions, the goal, the observation above | diagnosis quoting the agent, kept only if the quote is in its text; guidance recalling the goal, unless it has one not yet received; judged on its next iteration (applied: no drift; effective: results closer to the goal) |
| | no improvement in two iterations | | diagnosis; advice to the agent |
| provenance | redundant computation, LLM call without tool calls, task in error | Flowcept records | diagnoses |

The rules run as soon as an event arrives. The LLM's interpretation (a candidate explanation, a procedure draft, the
checkable form of a statement, advice) goes to a queue of its own, served only when no memory event is waiting: a
slow, shared or rate-limited LLM never delays the deterministic findings and their guidance. A statement naming no
molecule, number or motif is not sent to the LLM (it fits no checkable form). `investigate(node)` gives the LLM a
bounded subgraph (depth 2, 20 nodes) as text, never the whole graph. Events and tasks are processed once (Redis
consumer groups); one whose processing fails, for example because the LLM is unavailable, stays pending and is
retried. The provenance records received online are counted, so a loss on
Flowcept's channel is visible in the evaluation. After a run, `--post` writes a report: Flowcept's own summary,
findings, procedures and their history, guidance outcomes, coordination, memory and edge counts.

## Design decisions

| Decision | Reason |
|---|---|
| A property graph in GAIED's Redis; no graph database | Reuse the deployment; the volume is small; the same model fits Neo4j or FalkorDB later |
| Relations only in the graph | One source of truth; an entry never holds another node's id |
| No relation extracted by an LLM; every edge has an origin | Edges come from code; what an LLM proposes is marked and never counted as evidence |
| Few types, no overlap (M2: 3 types; M3, M4: 1 each) | Every label serves a rule or a metric |
| One topic per kind of entry, one producer per topic, enforced by Redis ACL | Legitimacy is where information is stored: a hypothesis cannot be taken for a result, and no process can write what it does not produce |
| Two reliability axes (declared status, computed verdict) | Replaces overlapping scales; a verdict can change without rewriting the statement |
| One procedure per failure class and motif | Two failing motifs give two procedures, each with its own history |
| Standard retrieval components (BM25, embeddings, RRF), one domain channel | Recognizable, no tuned weights; the domain is isolated |
| M1 keeps every completed measurement; one attempt per iteration | Reuse, the lock and the judgement of guidance need them; any selection would be an arbitrary threshold |
| "Repeated" means at least two occurrences | Definition of the word, not a tuned threshold |
| `PGMEM_MODE`: `off`, `basic` (results shared, lock, team list), `structured` (the whole memory, prompt sections, `query_memory`), `full` (+ the analysis agent's guidance) | The four comparison conditions |

Changes to the original GAIED code are minimal and marked: `[pgmem]` (memory hooks, xTB conditions and convergence
in provenance, agent and node in each LLM call record), `[provenance-fix]` (the xTB task is recorded from the agent
process: the pool worker is a fork whose Flowcept buffer is never flushed), `[gaied-docker ...]` (local execution;
`tool_calling` retries at most `TOOL_CALL_RETRIES` times when the LLM gives no parsable tool call).

## Limitations

- Guidance is judged once per agent and delivery round, on the next proposals and their outcome; "applied" is
  visible behaviour. Guidance without a machine-checkable part (LLM advice) is not judged, so never reminded.
- Paraphrase detection depends on the embedding model and its threshold (`PGMEM_CLAIM_SIMILARITY`): the guards
  prevent merging statements that differ in molecules, numbers, negation, direction or comparison order, not two
  statements that differ in some other way the embeddings miss; every merge keeps the paraphrase for audit.
- A procedure for one motif is judged effective when no new failure of its class occurs; after a change of the
  failing motif it is reported as no longer effective, while a new procedure is derived for the new motif.
- Nothing revises the memory: a contradicted statement or an outdated procedure stays, marked by its verdict,
  diagnosis and guidance, until an agent writes a new one.
- Verdicts cover four forms of statement and depend on the LLM's reading of the statement into one of them.
- The evidence an agent cites is not checked as such; the verdict checks the statement against all reliable results.
- Motifs come from a closed vocabulary; molecules RDKit cannot read get no molecule node.
- The lock prevents simultaneous computations only: a molecule that failed can be proposed again later.
- Memories of earlier versions of `pgmem` are not converted: every experiment uses a new namespace (v4 stores
  each topic under its own keys).
- The ACL users protect the memory from the pgmem processes; Redis's default user, used by Flowcept, Academy and
  Parsl, can still write everything unless the deployment restricts it.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `PGMEM_MODE` | `off` | `off`, `basic`, `structured`, `full` |
| `PGMEM_NAMESPACE` | `default` | memory namespace (a new one per experiment) |
| `PGMEM_GOAL` | `find molecules with high ionization energy` | the campaign goal, written in the memory if it has none (the same goal as GAIED's prompt) |
| `REDIS_HOST`, `REDIS_PORT` | `localhost`, `6379` | Redis server |
| `PGMEM_REDIS_USER`, `PGMEM_REDIS_PASSWORD` | unset | the ACL user of this process (`pgmem-agent`, `pgmem-analyzer`, `pgmem-human`); unset: Redis's default user |
| `PGMEM_ACL_AGENT_PASSWORD`, `PGMEM_ACL_ANALYZER_PASSWORD`, `PGMEM_ACL_HUMAN_PASSWORD` | unset | passwords of the ACL users, for `python -m pgmem.acl setup` only |
| `PGMEM_RETRIEVAL_LIMIT` | `5` | entries per section of a prompt |
| `PGMEM_CHANNELS` | `bm25,semantic,chem,graph` | retrieval channels (ablations) |
| `PGMEM_EMBED_MODEL`, `OLLAMA_URL` | `nomic-embed-text`, `http://localhost:11434` | embedding model of the semantic channel (off for the process if unreachable) |
| `PGMEM_ON_DEMAND`, `PGMEM_MEMORY_QUERIES` | `true`, `2` | the `query_memory` tool and its rounds per decision |
| `PGMEM_CLAIM_TTL_S` | `600` | expiry of a per-molecule lock |
| `PGMEM_CLAIM_DEDUP`, `PGMEM_CLAIM_SIMILARITY` | `true`, `0.9` | merge paraphrased statements; cosine threshold of their embeddings, after the guards |
| `PGMEM_ANALYZER_LLM` | `true` | `false`: the analysis agent runs its deterministic rules only (its LLM queue is not served) |
| `PGMEM_ANALYSIS_DEPTH` | `3` | how far the analysis agent follows what rests on a node |
| `PGMEM_ANALYSIS_SOURCES` | `memory,provenance` | sources the analysis agent analyzes (the judgement of guidance always runs) |
| `PGMEM_PROVENANCE` | `auto` | `auto`, `stream`, `jsonl`, `none` |
| `PGMEM_JSONL_GLOB` | `output/flowcept_buffer_*.jsonl` | Flowcept files read by the analysis agent |
| `PGMEM_FAULTS`, `PGMEM_FAULTS_LOG` | unset | fault injection (`pgmem/faults.py`) and its ground-truth log |
| `TOOL_CALL_RETRIES` | `3` | retries when the LLM gives no tool call |
| `LLM_PROVIDER=openai`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` | | an API in the OpenAI format instead of Ollama (`docker/env.example.txt`) |
| `LLM_RPM`, `LLM_RPD` | unset | the API key's quota per minute and per day: every process using the key waits for a free slot (counted in Redis); a 429 answer is retried after the delay the provider gives; an exhausted daily quota stops the run |
| `LLM_SEND_SEED` | `true` | send `LLM_SEED` to the API (set `false` if the provider rejects it) |
| `LLM_PROVIDER=scripted` (+ `OLLAMA_MODEL=scripted`) | | scripted LLM and embeddings for tests; `SCRIPTED_DELAY_S` imitates latency |
| `LLM_SEED` | unset | sampling seed of the Ollama model (paired evaluation runs) |

## Running

From `GAIED/docker` (see `INSTALLATION.md`):

```bash
docker compose up -d redis
# analysis agent, in the background
docker compose --profile analysis run -d --rm --no-deps --name pgmem-analyzer -e PGMEM_NAMESPACE=run1 analyzer
# campaign
docker compose run --rm --no-deps -e PGMEM_MODE=full -e PGMEM_NAMESPACE=run1 -e "SEEDS=CNC(N)=O,CNC(N)=O" -e MAX_ITERATIONS=3 gaied
# memory, post-execution report, shareable zip
docker compose run --rm --no-deps -e PGMEM_NAMESPACE=run1 gaied python -m pgmem.show
docker compose run --rm --no-deps -e PGMEM_NAMESPACE=run1 gaied python -m pgmem.goal   # or: set "..."
docker compose run --rm --no-deps -e PGMEM_NAMESPACE=run1 analyzer python -m pgmem.analyzer --post
docker stop pgmem-analyzer
docker compose run --rm --no-deps gaied python -m pgmem.collect --namespace run1
```

With a model served by Ollama on the host, add `-e OLLAMA_URL=http://host.docker.internal:11434
-e OLLAMA_MODEL=<model> -e LLM_MODEL=<model> -e PGMEM_EMBED_MODEL=<embedding model>`. For a quick check without a
model, add `-e LLM_PROVIDER=scripted -e OLLAMA_MODEL=scripted -e SCRIPTED_DELAY_S=2`.

## Tests

Redis required (`REDIS_HOST`, `REDIS_PORT`):

```bash
python tests/test_graph.py              # the graph: edges, both directions, traversal, duplicates, deletion
python tests/test_topics.py             # topics: physical separation, one producer per topic, Redis ACL users
python tests/test_redundancy.py         # paraphrased statements merged; guidance resent while not applied/effective
python tests/test_pgmem.py              # memory, retrieval, verdicts, analysis agent (scripted LLM, no xTB)
python tests/test_pgmem_agent_loop.py   # GAIED's real agents and LangGraph loop with the analysis agent
python tests/test_pgmem_flowcept.py     # Flowcept online channel and post-execution analysis
```

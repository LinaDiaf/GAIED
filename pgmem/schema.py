"""
The nodes of the shared memory, organized in five spaces. A space is defined by who writes it and what question it
answers; each space has a single writer, its own node types, its own life cycle and its own topic (pgmem/store.py).

  S1 observations   What happened?                   written by code only (the tool wrapper, from the computation)
     obs            one computation: entity, outcome (a value or a failure class), conditions, Flowcept task
  S2 experiences    What did the agents do and say?  written by each scientific agent, for itself
     att            one iteration: plan and conclusion excerpts, proposals, what was known when proposing
     clm            one statement of an agent, with the epistemic status it declares (a candidate, never a fact)
  S3 judgments      What does the analysis agent conclude about it?   written by the analysis agent
     jdg            kind diagnosis | verdict | assessment | explanation | retraction (append-only)
  S4 consolidated   What does the team know and know how to do?       written by the analysis agent, by promotion
     fact           kind feature_effect | group_statement | failure_boundary: a generalization that passed the
                    promotion rule
     proc           a procedure for a failure class on entities with a feature, derived from a failure boundary
  S5 guidance       What should an agent do now?     written by the analysis agent, read by the scientific agents
     gd             a message to one agent or all, with a machine-checkable expectation

Nodes are immutable. What changes is expressed by new nodes and edges: a new verdict supersedes the previous one, a
retraction withdraws a fact, an assessment records what a piece of guidance gave. Two independent reliability axes:
the epistemic status an author declares (observation, hypothesis, explanation) and the verdict computed by code
(supported, contradicted, inconclusive), kept in different spaces (S2 and S3).
"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

from .domain import DOMAIN

SPACES = ("S1", "S2", "S3", "S4", "S5")
TYPES = {"obs": "S1", "att": "S2", "clm": "S2", "jdg": "S3", "fact": "S4", "proc": "S4", "gd": "S5"}
SPACE_TYPES = {s: tuple(t for t, sp in TYPES.items() if sp == s) for s in SPACES}
LEVEL = {"ent": 0, "feat": 0, "S1": 1, "S2": 2, "S3": 3, "S4": 4, "S5": 5}
EPISTEMIC_STATUS = ("observation", "hypothesis", "explanation")
JUDGMENT_KINDS = ("diagnosis", "verdict", "assessment", "explanation", "retraction")
FACT_KINDS = ("feature_effect", "group_statement", "failure_boundary")
# the problem types the analysis agent tells apart in its diagnoses and guidance
PROBLEM_TYPES = ("technical_failure", "data_quality", "workflow", "scientific_contradiction")
ANALYST = "analysis-agent"
CODE = "code"


def node_type(node_id: str) -> str:
    return node_id.split(":", 1)[0]


def space_of(node_id: str) -> str | None:
    return TYPES.get(node_type(node_id))


def now() -> float:
    return time.time()


def entity_node(x: str) -> str:
    return f"ent:{DOMAIN.canonical(x)}"


def feature_node(name: str) -> str:
    return f"feat:{name}"


def _status(s: str) -> str:
    if s not in EPISTEMIC_STATUS:
        raise ValueError(f"epistemic status must be one of {EPISTEMIC_STATUS}")
    return s


@dataclass
class Node:
    type: str                            # obs, att, clm, jdg, fact, proc, gd
    text: str                            # one human-readable sentence
    author: str                          # the writer of the space (code, an agent, the analysis agent)
    key: str = ""                        # exact-retrieval key: entity, agent, rule key...
    kind: str = ""                       # sub-type within the node type (judgment kind, fact kind)
    data: dict[str, Any] = field(default_factory=dict)
    prov: list[dict] = field(default_factory=list)      # Flowcept references (task, workflow, campaign)
    campaign_id: str | None = None
    id: str = ""
    created_at: float = 0.0

    def __post_init__(self) -> None:
        if self.type not in TYPES:
            raise ValueError(f"unknown node type {self.type}")
        self.id = self.id or f"{self.type}:{uuid.uuid4().hex[:12]}"
        self.created_at = self.created_at or now()

    @property
    def space(self) -> str:
        return TYPES[self.type]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Node":
        return cls(**d)


# ============================================================================== S1 observations
def observation(entity: str, spelling: str, value: float | None, failure_class: str | None, error: str,
                conditions: dict, agent: str, iteration: int, prov: dict, campaign_id: str | None = None) -> Node:
    """One computation and its outcome: a value, or a failure class (exactly one of them)."""
    if (value is None) == (failure_class is None):
        raise ValueError("an observation has either a value or a failure class")
    q, unit = DOMAIN.quantity, DOMAIN.unit
    text = (f"{q} of {entity} = {value:.6g} {unit}".rstrip() if value is not None
            else f"computation of {entity} failed ({failure_class})")
    return Node("obs", text, CODE, key=entity, kind="value" if value is not None else "failed",
                data={"entity": entity, "spelling": spelling or entity, "quantity": q, "unit": unit, "value": value,
                      "failure_class": failure_class, "error": (error or "")[:500], "conditions": conditions,
                      "agent": agent, "iteration": iteration},
                prov=[prov], campaign_id=campaign_id)


# ============================================================================== S2 experiences
def attempt(agent: str, iteration: int, proposed: list[str], proposed_at: float | None, known: list[str],
            failed: list[str], reused: list[str], plan_excerpt: str, conclusion_excerpt: str,
            prov: list[dict] | None = None, campaign_id: str | None = None) -> Node:
    """One iteration of an agent, as the agent lived it: what it planned, proposed and concluded, and what the
    memory already held about its proposals when it made them. Its outcome is not stored: it is read from the
    observations it RAN (no copy of S1)."""
    return Node("att", f"{agent}, iteration {iteration}: {len(proposed)} proposed, {len(reused)} reused",
                agent, key=agent,
                data={"iteration": iteration, "proposed": proposed, "proposed_at": proposed_at, "known": known,
                      "failed": failed, "reused": reused, "plan_excerpt": plan_excerpt,
                      "conclusion_excerpt": conclusion_excerpt},
                prov=prov or [], campaign_id=campaign_id)


def claim(statement: str, epistemic_status: str, agent: str, iteration: int, scope: str = "",
          uncertainty: str = "", prov: list[dict] | None = None, campaign_id: str | None = None) -> Node:
    """A statement of an agent. The evidence it cites are edges of origin llm (SUPPORTED_BY, CONTRADICTED_BY,
    EXPLAINS); whether the results agree is a verdict in S3, never a field of the claim."""
    return Node("clm", statement, agent, key=f"{agent}|{iteration}",
                data={"epistemic_status": _status(epistemic_status), "scope": scope, "uncertainty": uncertainty,
                      "iteration": iteration},
                prov=prov or [], campaign_id=campaign_id)


# ============================================================================== S3 judgments
def judgment(kind: str, rule: str, key: str, text: str, epistemic_status: str, problem_type: str | None = None,
             data: dict | None = None, prov: list[dict] | None = None, campaign_id: str | None = None) -> Node:
    if kind not in JUDGMENT_KINDS:
        raise ValueError(f"judgment kind must be one of {JUDGMENT_KINDS}")
    if problem_type is not None and problem_type not in PROBLEM_TYPES:
        raise ValueError(f"problem type must be one of {PROBLEM_TYPES}")
    return Node("jdg", text, ANALYST, key=key, kind=kind,
                data={"rule": rule, "epistemic_status": _status(epistemic_status), "problem_type": problem_type,
                      **(data or {})},
                prov=prov or [], campaign_id=campaign_id)


# ============================================================================== S4 consolidated memory
def fact(kind: str, key: str, text: str, data: dict, campaign_id: str | None = None) -> Node:
    if kind not in FACT_KINDS:
        raise ValueError(f"fact kind must be one of {FACT_KINDS}")
    return Node("fact", text, ANALYST, key=key, kind=kind, data=data, campaign_id=campaign_id)


def procedure(key: str, text: str, trigger: str, actions: str, expected_outcome: str, limitations: str,
              failure_class: str, feature: str | None, campaign_id: str | None = None) -> Node:
    """Reusable know-how for one failure class on entities with one feature; its record (applied, effective) is
    read from the assessments that ASSESS it."""
    return Node("proc", text, ANALYST, key=key,
                data={"trigger": trigger, "actions": actions, "expected_outcome": expected_outcome,
                      "limitations": limitations, "failure_class": failure_class, "feature": feature},
                campaign_id=campaign_id)


# ============================================================================== S5 guidance
def guidance(message: str, problem_type: str, epistemic_status: str, target: str, check: dict,
             campaign_id: str | None = None) -> Node:
    """A message to one agent ("*": every agent). `check` is what the next attempt of the agent is judged on."""
    if problem_type not in PROBLEM_TYPES:
        raise ValueError(f"problem type must be one of {PROBLEM_TYPES}")
    return Node("gd", message, ANALYST, key=target,
                data={"problem_type": problem_type, "epistemic_status": _status(epistemic_status), "target": target,
                      "check": check},
                campaign_id=campaign_id)

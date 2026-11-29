"""
LLM access for the analysis agent: the same client as GAIED's agents (docker/local_llm.py: Ollama or an OpenAI-format
API), or a scripted model (LLM_PROVIDER=scripted) for fast tests without any model.

The analysis agent uses the LLM only where interpretation is needed; what it returns is stored as proposed
(epistemic status hypothesis or explanation, edges of origin "llm"), never as a checked fact.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re

from .domain import DOMAIN


def _fill(template: str) -> str:
    """A prompt in the domain's words (pgmem/domain.py): the prompts themselves know no particular science."""
    words = {"WORKFLOW": DOMAIN.workflow, "ENTITIES": DOMAIN.entities, "ENTITY": DOMAIN.entity,
             "NOTATION": DOMAIN.notation, "FEATURE_NAMES": ", ".join(DOMAIN.feature_names) or "none",
             "FEATURE": DOMAIN.feature, "QUANTITY": DOMAIN.quantity.replace("_", " "),
             "UNIT": DOMAIN.unit or "its unit"}
    for k, v in words.items():
        template = template.replace(f"<<{k}>>", v)
    return template


EXPLAIN_FAILURES = _fill("""You analyze failed computations of a <<WORKFLOW>>.
Given <<ENTITIES>> whose computation failed with the same error class (and the <<FEATURE>> they share, if any),
propose a candidate explanation of why they fail and one short piece of advice for the agents. The agents only choose
which <<ENTITIES>> to compute: they cannot change the computation method or its settings, so the advice is about the
<<ENTITIES>> to propose or avoid. You only propose; nothing you say is taken as a confirmed cause.
Answer with ONLY a JSON object: {"explanation": "...", "advice": "..."}""")

SUGGEST_DIRECTION = _fill("""You advise an agent of a <<WORKFLOW>> whose recent iterations did not improve its best
result. Using the team's results, failures and knowledge given below, suggest one concrete change of direction.
Answer with ONLY a JSON object: {"advice": "..."}""")

DRAFT_PROCEDURE = _fill("""From several failed computations of a <<WORKFLOW>> that show the same pattern, write one
reusable procedure for future agents. The agents only choose which <<ENTITIES>> to compute (they cannot change the
computation method or its settings), so the actions are about the <<ENTITIES>> to propose or avoid. Be specific;
state its limits. The team's knowledge related to the pattern is listed with ids: give the ids of the statements that
justify the procedure, if any.
Answer with ONLY a JSON object: {"text": "...", "trigger": "...", "preconditions": "...", "actions": "...",
"expected_outcome": "...", "limitations": "...", "justified_by": ["<statement id>", ...]}""")

EXTRACT_CLAIM = _fill("""You turn one scientific statement about the <<QUANTITY>> of <<ENTITIES>> into a structured
claim that can be checked against measured values (in <<UNIT>>). Use exactly one of these forms, or "none" if the
statement cannot be checked this way:
{"form": "value", "entity": "<<<NOTATION>>>", "value": <number>}               the <<ENTITY>>'s value is about this
{"form": "bound", "entity": "<<<NOTATION>>>", "relation": "above|below", "value": <number>}
{"form": "comparison", "a": "<<<NOTATION>>>", "relation": "higher|lower", "b": "<<<NOTATION>>>"}   a's value is
                                    higher/lower than b's
{"form": "feature_effect", "feature": "<one of: <<FEATURE_NAMES>>>", "direction": "increases|decreases"}
                                    <<ENTITIES>> with this <<FEATURE>> have higher/lower values than those without it
{"form": "none"}
Write each <<ENTITY>> exactly as in the statement or in the list of measured <<ENTITIES>>. Answer with the JSON
only.""")

GOAL_CHECK = """You check whether an agent of a scientific team still pursues the campaign goal given below.
Read the agent's plan and conclusions of one iteration. The agent drifts when its own words show that it now pursues
something else: the opposite direction, another target, a constraint of the goal ignored, a side question made its
aim. A prediction that turns out wrong, a failed attempt, an exploration step or a hypothesis test that still serves
the goal is not a drift. An observation about the agent's results may be given: it is not a drift by itself.
If it drifts, copy the one sentence of the agent's text that shows it, exactly as written.
Answer with ONLY a JSON object: {"aligned": true|false, "quote": "<the sentence, if not aligned>", "reason": "..."}"""

_JSON = re.compile(r"\{.*\}", re.S)


def parse_json(text: str) -> dict:
    m = _JSON.search(text or "")
    if not m:
        return {}
    try:
        d = json.loads(m.group(0), strict=False)    # models write line breaks inside strings
        return d if isinstance(d, dict) else {}
    except ValueError:
        return {}


class AnalysisLLM:
    def __init__(self, provider: str | None = None) -> None:
        self.provider = (provider or os.environ.get("LLM_PROVIDER", "ollama")).lower()
        self.calls = 0
        self._client = None

    def _real(self):
        if self._client is None:
            from local_llm import OllamaLLM          # docker/local_llm.py, on PYTHONPATH in the container
            self._client = OllamaLLM(model=os.environ.get("LLM_MODEL") or os.environ.get("OLLAMA_MODEL") or "")
        return self._client

    def ask(self, system: str, user: str) -> str:
        self.calls += 1
        if self.provider == "scripted":
            return scripted(system, user)
        from langchain.messages import HumanMessage, SystemMessage
        resp = asyncio.run(self._real().ainvoke([SystemMessage(content=system), HumanMessage(content=user)]))
        return resp.content

    def ask_json(self, system: str, user: str) -> dict:
        text = self.ask(system, user)
        d = parse_json(text)
        if not d:   # make an unusable answer visible (e.g. cut by NUM_PREDICT, or not JSON)
            logging.getLogger("pgmem.llm").warning("LLM answer is not a JSON object (%d chars): %r ... %r",
                                                   len(text or ""), (text or "")[:300], (text or "")[-200:])
        return d


def scripted(system: str, user: str) -> str:
    """Deterministic answers for tests: shape-correct, content derived from the input."""
    if system == EXPLAIN_FAILURES:
        return json.dumps({"explanation": "The failing entities share the error class reported by the workflow.",
                           "advice": "Avoid proposing entities similar to the failing ones."})
    if system == EXTRACT_CLAIM:
        m = re.search(r"\bof (\S+) is (above|below) (-?[0-9.]+)", user)
        if m:
            return json.dumps({"form": "bound", "entity": m.group(1), "relation": m.group(2),
                               "value": float(m.group(3))})
        return json.dumps({"form": "none"})
    if system == GOAL_CHECK:            # a plan line stating the lowest value as its aim is the scripted drift
        m = re.search(r"^.*\blowest\b.*$", user.split("\n\n", 1)[-1], re.M)
        return json.dumps({"aligned": False, "quote": m.group(0).strip(), "reason": "aims at the lowest value"}
                          if m else {"aligned": True, "quote": "", "reason": "pursues the goal"})
    if system == SUGGEST_DIRECTION:
        return json.dumps({"advice": "Explore a different scaffold than the last iterations (scripted advice)."})
    if system == DRAFT_PROCEDURE:
        return json.dumps({"text": "Avoid entities that repeatedly fail with this error class.",
                           "trigger": "a proposed entity resembles entities that failed with this error class",
                           "preconditions": "the error class has been observed at least twice",
                           "actions": "replace the entity by one without the shared feature",
                           "expected_outcome": "no new failure of this class",
                           "limitations": "based only on the failures observed in this memory",
                           "justified_by": re.findall(r"\[(m3:[0-9a-f]+)\]", user)[:1]})
    return "{}"

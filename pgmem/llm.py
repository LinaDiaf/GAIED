"""
LLM access for the analysis agent: the same client as GAIED's agents (docker/local_llm.py: Ollama or an OpenAI-format
API), or a scripted model (LLM_PROVIDER=scripted) for fast tests without any model.

The analysis agent uses the LLM where interpretation is needed and for strategy advice; what it returns is stored as
proposed (epistemic status hypothesis or explanation, edges of origin "llm"), never as a checked fact, and strategy
advice reaches the agents only after code has checked it against the results.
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

DRAFT_PROCEDURE = _fill("""From several failed computations of a <<WORKFLOW>> that show the same pattern, write one
reusable procedure for future agents. The agents only choose which <<ENTITIES>> to compute (they cannot change the
computation method or its settings), so the actions are about the <<ENTITIES>> to propose or avoid. Be specific;
state its limits.
Answer with ONLY a JSON object: {"text": "...", "trigger": "...", "actions": "...", "expected_outcome": "...",
"limitations": "..."}""")

EXTRACT_CLAIM = _fill("""You turn one scientific statement about the <<QUANTITY>> of <<ENTITIES>> into a structured
claim that can be checked against measured values (in <<UNIT>>). A subject is either one <<ENTITY>>, written in
<<NOTATION>>, or the group of <<ENTITIES>> that have a <<FEATURE>>, written "feature:<name>" with a name from:
<<FEATURE_NAMES>>. Use exactly one of these forms, or "none" if the statement cannot be checked this way:
{"form": "value", "entity": "<<<NOTATION>>>", "value": <number>}        one <<ENTITY>>'s value is about this
{"form": "bound", "entity": "<subject>", "relation": "above|below", "value": <number>}
                                    the value of an <<ENTITY>>, or the mean value of a group, is above/below a number
{"form": "comparison", "a": "<subject>", "relation": "higher|lower", "b": "<subject>"}
                                    a's value (or mean value) is higher/lower than b's
{"form": "feature_effect", "feature": "<name>", "direction": "increases|decreases"}
                                    <<ENTITIES>> with this <<FEATURE>> have higher/lower values than those without it
{"form": "none"}
Write each <<ENTITY>> exactly as in the statement or in the list of measured <<ENTITIES>>. Answer with the JSON
only.""")

ADVISE_STRATEGY = _fill("""You advise a team of agents running a <<WORKFLOW>>; the campaign goal is given above. From
the team's results below (computed values of the <<QUANTITY>>, grouped by <<FEATURE>>, the best <<ENTITIES>>, the
recent iterations, the established knowledge and the failures), recommend how the search should change to find
better <<ENTITIES>>. Typical recommendations: explore a new direction when the search stagnates, abandon a direction
whose results stay poor, refine around the best <<ENTITIES>>. The agents only choose which <<ENTITIES>> to compute (they
cannot change the computation method); every <<ENTITY>> must be a candidate of the campaign goal. Use <<FEATURE>> names
only from: <<FEATURE_NAMES>>. Give at most 3 recommendations, each grounded in the numbers given (do not invent
values), with up to 3 example <<ENTITIES>> in <<NOTATION>> that the team has not computed yet.
Answer with ONLY a JSON object:
{"recommendations": [{"action": "explore|abandon|refine", "features": ["<name>", ...],
"examples": ["<<<NOTATION>>>", ...], "reason": "..."}]}""")

GOAL_CHECK = """You check whether an agent of a scientific team still pursues the campaign goal given below.
Read the agent's plan and conclusions of one iteration. The agent drifts when its own words show that it now pursues
something else: the opposite direction, another target, a constraint of the goal ignored, a side question made its
aim. A prediction that turns out wrong, a failed attempt, an exploration step or a hypothesis test that still serves
the goal is not a drift. Nor is reporting failed or missing results, doubting or checking the results or the
computational method, or concluding that nothing can be concluded yet: a drift is a different aim for what the
agent will do next, stated in its own words. An observation about the agent's results may be given: it is not a
drift by itself.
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
        self._client = None

    def _real(self):
        if self._client is None:
            from local_llm import OllamaLLM          # docker/local_llm.py, on PYTHONPATH in the container
            self._client = OllamaLLM(model=os.environ.get("LLM_MODEL") or os.environ.get("OLLAMA_MODEL") or "")
        return self._client

    def ask(self, system: str, user: str) -> str:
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
    if system == ADVISE_STRATEGY:      # refine the best feature, abandon the worst one listed
        feats = re.findall(r"^- (\w+): mean (-?[0-9.]+)", user, re.M)
        recs = []
        if feats:
            recs.append({"action": "refine", "features": [feats[0][0]], "examples": [],
                         "reason": "the best mean value of the team"})
        if len(feats) > 1:
            recs.append({"action": "abandon", "features": [feats[-1][0]], "examples": [],
                         "reason": "the lowest mean value of the team"})
        return json.dumps({"recommendations": recs})
    if system == DRAFT_PROCEDURE:
        return json.dumps({"text": "Avoid entities that repeatedly fail with this error class.",
                           "trigger": "a proposed entity resembles entities that failed with this error class",
                           "actions": "replace the entity by one without the shared feature",
                           "expected_outcome": "no new failure of this class",
                           "limitations": "based only on the failures observed in this memory"})
    return "{}"

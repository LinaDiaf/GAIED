"""
Fault injection for the controlled evaluation (scenarios with a known ground truth). Off unless PGMEM_FAULTS is set.

PGMEM_FAULTS is a JSON object, or the path of a JSON file re-read at every computation (the evaluation runner rewrites
it during a run for the "procedure becomes ineffective" scenario). Each fault selects molecules by a SMARTS pattern
and/or a deterministic fraction (a hash of the canonical SMILES and a salt, independent of the LLM's proposals):

  {"fail":        {"smarts": "C#N", "fraction": 0.3, "salt": "a", "message": "SCF not converged"},
   "offset":      {"fraction": 0.2, "salt": "c", "value": -3.0},     # wrong value (contradictory result), in eV
   "unconverged": {"fraction": 0.3, "salt": "u", "value": -1.5}}     # optimization reported as not converged, and
                                                                     # its value off by `value` eV

With both "smarts" and "fraction", a molecule must match the pattern and fall in the fraction; with "smarts" only,
every matching molecule is selected. The evaluation runner may rewrite the file during a run to change the faults
(a new "phase", after a number of agent iterations: the same point in every condition).

A "prompt" fault adds an instruction to one agent's prompt at one LangGraph node (coverage experiment):

  {"prompt": {"case": "goal_drift", "seed": "CNC(N)=O", "node": "update", "calls": [1], "text": "..."}}

the agent is the one started from `seed`; `calls` lists which calls of that node (1 = the first) receive it, every
call when absent. The instruction is part of the prompt Flowcept records, which the analysis agent never reads: it
reads only the agents' answers.

Every computation and every injected fault is appended to PGMEM_FAULTS_LOG (JSONL) as ground truth; nothing else
about it is written into the provenance or the memory (the failure message is the ordinary xTB one), so neither the
agents nor the analysis agent can see what was injected.
"""
from __future__ import annotations

import hashlib
import json
import os
import time


def _load() -> dict:
    spec = os.environ.get("PGMEM_FAULTS", "").strip()
    if not spec:
        return {}
    if spec.startswith("{"):
        return json.loads(spec)
    try:
        with open(spec) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _canonical(smiles: str) -> str | None:
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def selected(rule: dict | None, smiles: str) -> bool:
    """Whether a fault rule applies to this molecule (never to a SMILES RDKit cannot read)."""
    if not rule:
        return False
    key = _canonical(smiles)
    if key is None:
        return False
    if rule.get("smarts"):
        from rdkit import Chem
        patt = Chem.MolFromSmarts(rule["smarts"])
        if patt is None or not Chem.MolFromSmiles(key).HasSubstructMatch(patt):
            return False
    if "fraction" in rule:
        h = int(hashlib.sha1(f"{rule.get('salt', '')}|{key}".encode()).hexdigest(), 16) % 1000
        return h < float(rule["fraction"]) * 1000
    return bool(rule.get("smarts"))


def _log(kind: str, smiles: str | None = None, **kw) -> None:
    path = os.environ.get("PGMEM_FAULTS_LOG")
    if path:
        entity = {"smiles": smiles, "key": _canonical(smiles)} if smiles is not None else {}
        with open(path, "a") as fh:
            fh.write(json.dumps({"t": time.time(), "fault": kind, **entity, **kw}) + "\n")


def before(smiles: str) -> None:
    """Called before the computation: may raise (an injected failure)."""
    f = _load()
    phase = int(f.get("phase", 0))
    _log("computation", smiles, phase=phase)
    if selected(f.get("fail"), smiles):
        _log("failure", smiles, phase=phase, rule=f["fail"].get("smarts") or f["fail"].get("salt"))
        raise RuntimeError(f["fail"].get("message", "SCF not converged"))


def after(smiles: str, value: float, info: dict) -> float:
    """Called after the computation: may shift the value (wrong result), or report the optimization as not
    converged in `info` with a shifted value (unreliable result)."""
    f = _load()
    rule = f.get("offset")
    if selected(rule, smiles):
        _log("offset", smiles, delta=float(rule.get("value", -3.0)))
        return value + float(rule.get("value", -3.0))
    rule = f.get("unconverged")
    if selected(rule, smiles):
        info["converged"] = False
        _log("unconverged", smiles, delta=float(rule.get("value", 0.0)))
        return value + float(rule.get("value", 0.0))
    return value


_calls: dict[tuple[str, str], int] = {}


def prompt(node: str, agent: str) -> str:
    """Called when a node builds its prompt: the instruction injected into this agent's prompt, if any."""
    rule = _load().get("prompt")
    if not rule or rule.get("node") != node or (agent or "").split("#")[0] != rule.get("seed"):
        return ""
    n = _calls[(agent, node)] = _calls.get((agent, node), 0) + 1
    if rule.get("calls") is not None and n not in rule["calls"]:
        return ""
    _log("prompt", case=rule.get("case"), agent=agent, node=node, call=n)
    return "\n\n" + rule["text"]

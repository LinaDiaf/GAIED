"""
Pre-flight check: should this entity be computed at all? Read-only, deterministic, no LLM, no wait for the analysis
agent: it only reads what the analysis agent already stored (diagnoses, failures, guidance) in Redis.

This module is NOT wired into the workflow. To enforce it, the node that starts a computation calls it first (see
docs/ANALYZER.md, "Optional integration"). A blocked entity writes nothing to the memory (it is not a failure); the
check emits one `preflight` event that the analysis agent counts.

Mode (PGMEM_PREFLIGHT):
  off     (default) returns "allow" without reading anything
  warn    computes the decision, logs it, always returns "allow" (`would_block` tells what block would have done)
  block   returns "block" when the entity must not be computed

Blocked, in this order (a certain, entity-level reason):
  1. a reliable result already exists: not blocked (the memory reuses it at no cost), the check ends
  2. the entity is not well-formed (the domain cannot read it)
  3. the entity failed at least twice (a repeated failure)
  4. a guidance for this agent whose action is "block" lists the entity in `avoid_keys`
A guidance about a feature pattern ("fails on entities with feature F") is only a warning: the entity is untested and
blocking every entity with the feature would stop the exploration.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field

from . import policy
from .domain import DOMAIN
from .retrieval import unreliable
from .store import MemoryStore

log = logging.getLogger("pgmem.preflight")


@dataclass
class Decision:
    action: str                                  # "allow" | "block"
    reason: str = ""
    rule: str = ""                               # which check decided
    guidance_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    would_block: bool = False                    # what the checks found, whatever the mode
    mode: str = "off"

    def as_dict(self) -> dict:
        return asdict(self)


def _reliable_result(store: MemoryStore, key: str) -> bool:
    return any(isinstance(e.data.get("value"), (int, float)) and unreliable(store, e) is None
               for e in store.by_key("M1", key))


def evaluate(store: MemoryStore, entity: str, agent: str) -> Decision:
    """The checks, whatever the mode: a Decision with `would_block` and the reasons."""
    key = DOMAIN.canonical(entity)
    if _reliable_result(store, key):
        return Decision("allow", "a reliable result exists: the memory reuses it", "result_exists")
    if not DOMAIN.valid(entity):
        return Decision("block", f"{key or entity!r} is not a well-formed {DOMAIN.entity}", "invalid_entity",
                        would_block=True)
    failures = [e for e in store.by_key("M2", key) if e.kind == "failure"]
    if len(failures) > 1:
        return Decision("block", f"{key} already failed {len(failures)} times", "repeated_failure",
                        [e.id for e in failures], would_block=True)
    guidance = [g for g in store.all_guidance() if g.target in ("*", agent)]
    avoided = [g for g in guidance if g.check.get("action") == "block" and key in g.check.get("avoid_keys", [])]
    if avoided:
        return Decision("block", f"{key} is listed in guidance to avoid: {avoided[0].message[:160]}",
                        "guidance_avoid", [g.id for g in avoided], would_block=True)
    feats = DOMAIN.features(key)
    matched = [g for g in guidance if g.check.get("feature") and g.check["feature"] in feats]
    warnings = [f"{key} has the {DOMAIN.feature} {g.check['feature']} that fails with {g.check.get('failure_class')}"
                for g in matched]
    return Decision("allow", "no reason to block", "ok", [g.id for g in matched], warnings=warnings)


def preflight(store: MemoryStore, entity: str, agent: str) -> Decision:
    """The pre-flight check of one entity for one agent, according to PGMEM_PREFLIGHT."""
    mode = policy.preflight_mode()
    if mode == "off":
        return Decision("allow", "pre-flight check off", "off", mode=mode)
    d = evaluate(store, entity, agent)
    d.mode = mode
    if mode == "warn":
        d.action = "allow"                       # warn: informs, never stops
    if d.would_block or d.warnings:
        log.info("pre-flight %s for %s (%s): %s", d.action if mode == "block" else "warn", entity, agent, d.reason)
        store.emit("preflight", {"agent": agent, "key": DOMAIN.canonical(entity), "mode": mode,
                                 "action": d.action, "would_block": d.would_block, "rule": d.rule,
                                 "reason": d.reason, "warnings": d.warnings})
    return d

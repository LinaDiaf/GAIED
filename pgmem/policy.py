"""
Policy of the analysis agent: how serious a finding is and what to do about it, plus the settings of the rules that
the analysis agent added (behaviour detectors, scientific range check, pre-flight check).

Every finding (a diagnosis) and every guidance carries two labels, stored in the free `context` of the diagnosis and
the free `check` of the guidance (no change of the memory's schema):

  severity   low | medium | high        how much the finding matters
  action     allow | retry | block | stop | ask_human
             allow      nothing to prevent; informational
             retry      try again or change the approach (a new iteration, a different proposal)
             block      do not run or use the thing the finding is about (an entity, a result)
             stop       stop the run or the loop that produced the finding
             ask_human  a person should decide (scientific contradiction, goal drift)

The table below is the default policy: one entry per rule the analysis agent can emit. A finding whose impact
analysis shows statements or procedures resting on it is escalated by one level of severity.

Settings read from the environment (all optional; unset keeps the behaviour of earlier versions):

  PGMEM_PREFLIGHT        off (default) | warn | block      pre-flight check, see pgmem/preflight.py
  PGMEM_VALUE_BOUNDS     "lo,hi"                           physical bounds of the measured quantity
  PGMEM_LOOP_N           3                                 repetitions of a stalled node cycle that make a loop
  PGMEM_STORM_N          TOOL_CALL_RETRIES + 1 (4)         consecutive tool-less LLM calls that make a retry storm
  PGMEM_PROGRESS_NODES   simulate,conclude                 nodes that count as progress (a cycle with one is no loop)
"""
from __future__ import annotations

import math
import os
import statistics

from .domain import DOMAIN

ACTIONS = ("allow", "retry", "block", "stop", "ask_human")
SEVERITIES = ("low", "medium", "high")

# rule -> (severity, action)
RULE_POLICY: dict[str, tuple[str, str]] = {
    # memory: results and failures
    "redundant_computation": ("low", "block"),             # the same entity computed again
    "invalid_artifact": ("high", "block"),                 # a result that is unreliable (not converged, no value)
    "out_of_range_value": ("high", "block"),               # a value outside the physical bounds of the quantity
    "repeated_failure": ("medium", "block"),               # the same entity failed again: do not propose it
    "recurring_failure": ("medium", "block"),              # one failure class on entities sharing a feature
    "failure_explanation": ("low", "allow"),               # an LLM's candidate explanation: information
    # memory: statements and procedures
    "claim_contradicted": ("high", "ask_human"),
    "claim_contradicted_by_new_result": ("high", "ask_human"),
    "knowledge_on_unreliable_result": ("medium", "retry"),
    "procedure_no_longer_effective": ("medium", "ask_human"),
    "procedure_guidance": ("medium", "block"),             # a guidance that applies an existing procedure
    # memory: the agent's behaviour
    "repeated_proposals": ("low", "block"),
    "no_improvement": ("low", "retry"),
    "moving_away_from_goal": ("medium", "retry"),
    "goal_drift": ("medium", "ask_human"),
    # provenance
    "llm_without_tool_calls": ("low", "retry"),
    "task_error": ("medium", "retry"),
    "loop_detected": ("medium", "stop"),
    "retry_storm": ("medium", "stop"),
    "duration_outlier": ("low", "allow"),
}

DEFAULT_POLICY = ("low", "allow")       # a rule without an entry; tests check that no emitted rule lacks one


def policy_for(rule: str) -> tuple[str, str]:
    return RULE_POLICY.get(rule, DEFAULT_POLICY)


def escalate(severity: str) -> str:
    i = SEVERITIES.index(severity) if severity in SEVERITIES else 0
    return SEVERITIES[min(i + 1, len(SEVERITIES) - 1)]


def stamp(rule: str, escalated: bool = False) -> tuple[str, str]:
    """(severity, action) of a rule, one level more severe when things rest on the finding."""
    severity, action = policy_for(rule)
    return (escalate(severity) if escalated else severity), action


def worst(severities: list[str]) -> str:
    return max(severities, key=lambda s: SEVERITIES.index(s) if s in SEVERITIES else 0, default="low")


# ---------------------------------------------------------------------------------------------- settings
def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def loop_n() -> int:
    return max(2, _int("PGMEM_LOOP_N", 3))


def storm_n() -> int:
    """Consecutive tool-less LLM calls that make a storm: the first call and all its retries
    (TOOL_CALL_RETRIES + 1), i.e. the agent gave up for this iteration."""
    return max(2, _int("PGMEM_STORM_N", _int("TOOL_CALL_RETRIES", 3) + 1))


def progress_nodes() -> set[str]:
    return {x.strip() for x in os.environ.get("PGMEM_PROGRESS_NODES", "simulate,conclude").split(",") if x.strip()}


def preflight_mode() -> str:
    mode = os.environ.get("PGMEM_PREFLIGHT", "off").strip().lower()
    return mode if mode in ("off", "warn", "block") else "off"


# ---------------------------------------------------------------------------------------------- scientific range
def value_bounds() -> tuple[float, float] | None:
    """Physical bounds (lo, hi) of the measured quantity: PGMEM_VALUE_BOUNDS="lo,hi", else the domain's
    `value_bounds` if it defines one, else none (no range check)."""
    raw = os.environ.get("PGMEM_VALUE_BOUNDS", "").strip()
    if raw:
        try:
            lo, hi = (float(x) for x in raw.split(","))
            return (lo, hi) if lo < hi else None
        except ValueError:
            return None
    bounds = getattr(DOMAIN, "value_bounds", None)
    try:
        return (float(bounds[0]), float(bounds[1])) if bounds else None
    except (TypeError, ValueError, IndexError):
        return None


def range_issues(value) -> list[str]:
    """A finite value outside the physical bounds of the quantity (missing or non-finite values are the domain's
    own data-quality issue, not repeated here)."""
    b = value_bounds()
    if b is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return []
    lo, hi = b
    if value < lo or value > hi:
        unit = f" {DOMAIN.unit}" if DOMAIN.unit else ""
        return [f"value {value:.6g}{unit} is outside the physical bounds [{lo:g}, {hi:g}]{unit}"]
    return []


# ---------------------------------------------------------------------------------------------- outliers
OUTLIER_MIN_SAMPLES = 5
OUTLIER_MADS = 5.0       # slower than the median by more than 5 median absolute deviations


def is_outlier(sample: list[float], x: float) -> bool:
    """Whether x is an upper outlier of the sample: x > median + 5 * MAD (MAD: the median absolute deviation, not
    rescaled), with at least OUTLIER_MIN_SAMPLES values. A sample without spread (MAD 0) reports nothing."""
    if len(sample) < OUTLIER_MIN_SAMPLES:
        return False
    med = statistics.median(sample)
    mad = statistics.median(abs(v - med) for v in sample)
    return mad > 0 and x > med + OUTLIER_MADS * mad

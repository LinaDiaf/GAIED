"""
Verification of the agents' statements (S2) against the observations (S1): the verdict axis of reliability, written
as judgments in S3. The LLM only translates a statement into one of a few structured forms; the check is
deterministic, on reliable observations only (a value, no data-quality issue in the domain's sense, not flagged by
the analysis agent). V(X) is the measured value of entity X; tolerance and margin are the domain's.

  value           "V(X) is about v"                    |V(X) - v| <= value_tolerance
  bound           "V(X) is above / below v"            V(X) > v or < v
  comparison      "X has a higher / lower V than Y"    V(X) - V(Y), undecided within comparison_margin
  feature_effect  "feature F increases / decreases V"  Welch's t between entities with and without F,
                                                       |t| >= T_THRESHOLD and at least MIN_GROUP entities per group

Three verdicts: supported, contradicted, inconclusive (no checkable form, missing or unreliable results, no clear
difference). Missing evidence never gives "contradicted". A verdict says whether the team's current results agree
with a statement, not whether it is true.

Scaling: a check reads O(1) state. Values are indexed by entity and the feature groups are kept as sufficient
statistics (count, sum, sum of squares per feature), updated when an observation is admitted or flagged, so a
feature effect is tested without scanning the observations. A new observation re-checks only the statements in its
scope (those about its entity, and the feature effects), and a new verdict node is written only when the verdict
changes.
"""
from __future__ import annotations

import json
import math
import re

from .domain import DOMAIN
from .llm import EXTRACT_CLAIM
from .schema import ANALYST, Node, judgment

MIN_GROUP = 2                    # entities per group for a feature effect to be decided at all
T_THRESHOLD = 2.0                # roughly a 95 % two-sided level
FORMS = ("value", "bound", "comparison", "feature_effect")
ALL = "__all__"


def extraction_prompt() -> str:
    return EXTRACT_CLAIM


def could_be_checked(statement: str) -> bool:
    """Every checkable form names an entity, a number or a feature; a statement with none of them is not sent to
    the LLM."""
    return bool(DOMAIN.entities_in(statement) or re.search(r"\d", statement) or DOMAIN.features_named_in(statement))


def normalize(form: dict) -> dict:
    """Check the LLM's structured form; anything not checkable becomes {"form": "none"}."""
    if not isinstance(form, dict) or form.get("form") not in FORMS:
        return {"form": "none"}
    c = {"form": form["form"]}
    try:
        if c["form"] in ("value", "bound"):
            c["entity"], c["value"] = DOMAIN.canonical(form["entity"]), float(form["value"])
            ok = DOMAIN.valid(c["entity"])
            if c["form"] == "bound":
                c["relation"] = form.get("relation")
                ok = ok and c["relation"] in ("above", "below")
        elif c["form"] == "comparison":
            c["a"], c["b"] = DOMAIN.canonical(form["a"]), DOMAIN.canonical(form["b"])
            c["relation"] = form.get("relation")
            ok = DOMAIN.valid(c["a"]) and DOMAIN.valid(c["b"]) and c["relation"] in ("higher", "lower") \
                and c["a"] != c["b"]
        else:
            c["feature"], c["direction"] = form.get("feature"), form.get("direction")
            ok = c["feature"] in DOMAIN.feature_names and c["direction"] in ("increases", "decreases")
    except (KeyError, TypeError, ValueError):
        return {"form": "none"}
    return c if ok else {"form": "none"}


def entities_in_scope(form: dict) -> list[str]:
    """The entities whose new results can change the verdict ("*": every entity, for a feature effect)."""
    f = form.get("form")
    if f in ("value", "bound"):
        return [form["entity"]]
    if f == "comparison":
        return [form["a"], form["b"]]
    return ["*"] if f == "feature_effect" else []


# ---------------------------------------------------------------------------------------------- views
class DictView:
    """Reliable values given as a dict (entity -> (value, observation id)); used by the evaluation to re-check the
    verdicts with the true values."""

    def __init__(self, values: dict, unreliable: set | None = None) -> None:
        self.values, self.bad = values, unreliable or set()

    def value(self, entity: str):
        return self.values.get(entity)

    def only_unreliable(self, entity: str) -> bool:
        return entity in self.bad and entity not in self.values

    def groups(self, feature: str) -> tuple[list, list]:
        with_f = [(v, i) for k, (v, i) in self.values.items() if feature in DOMAIN.features(k)]
        without = [(v, i) for k, (v, i) in self.values.items() if feature not in DOMAIN.features(k)]
        return with_f, without

    def group_stats(self, feature: str):
        a, b = self.groups(feature)
        return _stats([v for v, _ in a]), _stats([v for v, _ in b])

    def evidence(self, feature: str, limit: int = 20) -> list[str]:
        return [i for _, i in self.groups(feature)[0]][:limit]


def _stats(xs: list[float]) -> tuple[int, float, float]:
    n = len(xs)
    return n, sum(xs), sum(x * x for x in xs)


class StoreView:
    """The analysis agent's indexes in Redis: the first reliable value of each entity, the entities that have only
    unreliable results, and the sufficient statistics of each feature group."""

    def __init__(self, store) -> None:
        self.s = store
        self.k_value, self.k_bad = store._k("analyzer", "value"), store._k("analyzer", "unreliable")
        self.k_stats = store._k("analyzer", "fstats")

    # ---- maintenance (called by the analysis agent on S1 events and on its own flags)
    def admit(self, entity: str, value: float, obs_id: str) -> bool:
        """Index the first reliable value of an entity; returns whether it is new."""
        if not self.s.r.hsetnx(self.k_value, entity, json.dumps([value, obs_id])):
            return False
        self._count(entity, value, +1)
        return True

    def withdraw(self, entity: str, obs_id: str) -> bool:
        """An observation flagged as unreliable: its value leaves the index and the statistics."""
        got = self.value(entity)
        if got is None or got[1] != obs_id:
            self.s.r.sadd(self.k_bad, entity)
            return False
        self.s.r.hdel(self.k_value, entity)
        self.s.r.sadd(self.k_bad, entity)
        self._count(entity, got[0], -1)
        return True

    def mark_unreliable(self, entity: str) -> None:
        self.s.r.sadd(self.k_bad, entity)

    def _count(self, entity: str, v: float, sign: int) -> None:
        pipe = self.s.r.pipeline()
        for f in list(DOMAIN.features(entity)) + [ALL]:
            pipe.hincrbyfloat(self.k_stats, f"{f}|n", sign)
            pipe.hincrbyfloat(self.k_stats, f"{f}|s", sign * v)
            pipe.hincrbyfloat(self.k_stats, f"{f}|ss", sign * v * v)
        pipe.execute()

    # ---- reads
    def value(self, entity: str):
        raw = self.s.r.hget(self.k_value, entity)
        return tuple(json.loads(raw)) if raw else None

    def only_unreliable(self, entity: str) -> bool:
        return bool(self.s.r.sismember(self.k_bad, entity)) and self.value(entity) is None

    def group_stats(self, feature: str):
        h = self.s.r.hmget(self.k_stats, [f"{x}|{k}" for x in (feature, ALL) for k in ("n", "s", "ss")])
        n, s, ss, N, S, SS = (float(x or 0) for x in h)
        return (int(round(n)), s, ss), (int(round(N - n)), S - s, SS - ss)

    def evidence(self, feature: str, limit: int = 20) -> list[str]:
        out = []
        for e in self.s.graph.incoming(f"feat:{feature}", ["HAS_FEATURE"]):
            got = self.value(e["source"][4:])
            if got is not None:
                out.append(got[1])
            if len(out) >= limit:
                break
        return out


# ---------------------------------------------------------------------------------------------- the check
def _mean_var(st: tuple[int, float, float]) -> tuple[float, float]:
    n, s, ss = st
    mean = s / n
    var = max(0.0, (ss - n * mean * mean) / (n - 1)) if n > 1 else 0.0
    return mean, var


def _v(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f} {DOMAIN.unit}".rstrip()


def check(form: dict, view, min_group: int = MIN_GROUP) -> dict:
    """Verdict of a structured claim: {verdict, reason, checkable, evidence, n}."""
    def missing(*keys) -> dict | None:
        for m in keys:
            if view.value(m) is None:
                why = "only unreliable results" if view.only_unreliable(m) else "no result yet"
                return {"verdict": "inconclusive", "reason": f"{m}: {why}", "checkable": True, "evidence": [],
                        "n": 0}
        return None

    def decided(ok: bool, reason: str, evidence: list, n: int) -> dict:
        return {"verdict": "supported" if ok else "contradicted", "reason": reason, "checkable": True,
                "evidence": evidence, "n": n}

    f = form.get("form")
    if f in ("value", "bound"):
        if (r := missing(form["entity"])) is not None:
            return r
        v, oid = view.value(form["entity"])
        if f == "value":
            return decided(abs(v - form["value"]) <= DOMAIN.value_tolerance,
                           f"measured {_v(v)} vs stated {_v(form['value'])}", [oid], 1)
        return decided(v > form["value"] if form["relation"] == "above" else v < form["value"],
                       f"measured {_v(v)}, stated {form['relation']} {_v(form['value'])}", [oid], 1)
    if f == "comparison":
        if (r := missing(form["a"], form["b"])) is not None:
            return r
        (va, ea), (vb, eb) = view.value(form["a"]), view.value(form["b"])
        reason = f"{form['a']} {_v(va)} vs {form['b']} {_v(vb)}"
        if abs(va - vb) <= DOMAIN.comparison_margin:
            return {"verdict": "inconclusive", "reason": reason + " (equal within the margin)", "checkable": True,
                    "evidence": [], "n": 2}
        return decided(va > vb if form["relation"] == "higher" else va < vb, reason, [ea, eb], 2)
    if f == "feature_effect":
        feat = form["feature"]
        with_f, without = view.group_stats(feat)
        n = min(with_f[0], without[0])
        if n < min_group:
            return {"verdict": "inconclusive", "checkable": True, "evidence": [], "n": n,
                    "reason": f"{with_f[0]} result(s) with {feat}, {without[0]} without (need {min_group} each)"}
        (ma, va), (mb, vb) = _mean_var(with_f), _mean_var(without)
        diff = ma - mb
        se = math.sqrt(va / with_f[0] + vb / without[0])
        t = diff / se if se > 0 else (math.copysign(math.inf, diff) if diff else 0.0)
        reason = (f"mean {_v(ma, 2)} with {feat} (n={with_f[0]}) vs {_v(mb, 2)} without (n={without[0]}), "
                  f"t={t:.1f}")
        if abs(t) < T_THRESHOLD:
            return {"verdict": "inconclusive", "reason": reason + " (no clear difference)", "checkable": True,
                    "evidence": [], "n": n}
        return decided(diff > 0 if form["direction"] == "increases" else diff < 0, reason, view.evidence(feat), n)
    return {"verdict": "inconclusive", "reason": "cannot be checked against the results", "checkable": False,
            "evidence": [], "n": 0}


# ---------------------------------------------------------------------------------------------- verdict nodes
def latest_verdict(store, claim_id: str) -> Node | None:
    vid = store.r.hget(store._k("analyzer", "verdict"), claim_id)
    return store.get(vid) if vid else None


def record(store, c: Node, form: dict, result: dict, trigger: str, campaign_id: str | None = None) \
        -> tuple[Node | None, str | None]:
    """Write a verdict on a claim as a judgment (S3) when it differs from the latest one: JUDGES the claim,
    SUPERSEDES the previous verdict, SUPPORTED_BY / CONTRADICTED_BY the observations it used. Returns (the new
    verdict or None if unchanged, the previous verdict)."""
    prev = latest_verdict(store, c.id)
    prev_v = prev.data["verdict"] if prev is not None else None
    if prev is not None and prev_v == result["verdict"] and prev.data.get("form") == form:
        return None, prev_v
    j = judgment("verdict", "claim_check", c.id, f"Verdict on \"{c.text[:160]}\": {result['verdict']} "
                 f"({result['reason']})", "observation", None,
                 {"form": form, "verdict": result["verdict"], "reason": result["reason"],
                  "checkable": result["checkable"], "n": result.get("n", 0), "trigger": trigger},
                 campaign_id=campaign_id)
    store.add(j, {"claim": c.id, "verdict": result["verdict"], "previous": prev_v})
    store.link(j.id, c.id, "JUDGES", ANALYST)
    if prev is not None:
        store.link(j.id, prev.id, "SUPERSEDES", ANALYST)
    rel = {"supported": "SUPPORTED_BY", "contradicted": "CONTRADICTED_BY"}.get(result["verdict"])
    for oid in result["evidence"] if rel else []:
        if store.exists(oid):
            store.link(j.id, oid, rel, ANALYST, check=form.get("form"))
    store.r.hset(store._k("analyzer", "verdict"), c.id, j.id)
    return j, prev_v

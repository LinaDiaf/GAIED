"""
Verification of the agents' statements (S2) against the observations (S1): the verdict axis of reliability, written
as judgments in S3. The LLM only translates a statement into one of a few structured forms; the check is
deterministic, on reliable observations only (a value, no data-quality issue in the domain's sense, not flagged by
the analysis agent). V(X) is the measured value of entity X; tolerance and margin are the domain's.

  value           "V(X) is about v"                    |V(X) - v| <= value_tolerance
  bound           "V(X) is above / below v"            V(X) > v or < v
                  "group G is above / below v"         one-sample t of the mean of G against v
  comparison      "X has a higher / lower V than Y"    V(X) - V(Y), undecided within comparison_margin
                  with a group on one or both sides    one-sample t (a group against an entity's value) or Welch's t
                                                       (two groups)
  feature_effect  "feature F increases / decreases V"  Welch's t between entities with and without F

A subject is an entity or a group: the entities that have a feature ("feature:<name>"). Every t test needs at least
MIN_GROUP entities per group and is decided at the two-sided 5 % level of Student's t for its degrees of freedom
(n - 1 for one sample, Welch-Satterthwaite for two groups, rounded down): with few results a larger |t| is needed
(12.7 with 2 entities, 4.30 with 3, about 2.8 for 3 against 3). A group statement is a generalization, which the
analysis agent may promote to S4 when its verdict is supported with k entities per group. A statement is re-checked
when new results arrive, so the level is that of each check, not of the whole campaign.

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

MIN_GROUP = 2                    # entities per group for a group statement to be decided at all
# two-sided 5 % critical values of Student's t by degrees of freedom (1-30); above 30, the normal value
T_CRITICAL = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
              2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
              2.045, 2.042)


def t_critical(df: float) -> float:
    """The two-sided 5 % critical value for `df` degrees of freedom, rounded down (the stricter value)."""
    if not math.isfinite(df):
        return 1.96
    d = int(math.floor(df + 1e-9))          # 4.0 computed as 3.9999... is 4
    return math.inf if d < 1 else T_CRITICAL[d - 1] if d <= len(T_CRITICAL) else 1.96


def _welch(sa: tuple[int, float, float], sb: tuple[int, float, float]) -> tuple[float, float]:
    """Welch's t of mean(a) - mean(b) and its Welch-Satterthwaite degrees of freedom."""
    (ma, va), (mb, vb) = _mean_var(sa), _mean_var(sb)
    qa, qb = va / sa[0], vb / sb[0]
    se = math.sqrt(qa + qb)
    if se == 0:
        return (math.copysign(math.inf, ma - mb) if ma != mb else 0.0), math.inf
    return (ma - mb) / se, (qa + qb) ** 2 / (qa ** 2 / (sa[0] - 1) + qb ** 2 / (sb[0] - 1))
FORMS = ("value", "bound", "comparison", "feature_effect")
ALL = "__all__"


def extraction_prompt() -> str:
    return EXTRACT_CLAIM


def could_be_checked(statement: str) -> bool:
    """Every checkable form names an entity, a number or a feature; a statement with none of them is not sent to
    the LLM."""
    return bool(DOMAIN.entities_in(statement) or re.search(r"\d", statement) or DOMAIN.features_named_in(statement))


GROUP = "feature:"


def _subject(x) -> str | None:
    """An entity in its canonical spelling, or a group "feature:<name>" of the domain's vocabulary; None if neither."""
    x = str(x).strip()
    if x.lower().startswith(GROUP):
        name = x[len(GROUP):].strip().lower().replace(" ", "_")
        return GROUP + name if name in DOMAIN.feature_names else None
    k = DOMAIN.canonical(x)
    return k if DOMAIN.valid(k) else None


def is_group(subject: str) -> bool:
    return subject.startswith(GROUP)


def involves_group(form: dict) -> bool:
    return form.get("form") == "feature_effect" or any(
        is_group(str(form.get(k, ""))) for k in ("entity", "a", "b"))


def normalize(form: dict) -> dict:
    """Check the LLM's structured form; anything not checkable becomes {"form": "none"}."""
    if not isinstance(form, dict) or form.get("form") not in FORMS:
        return {"form": "none"}
    c = {"form": form["form"]}
    try:
        if c["form"] in ("value", "bound"):
            c["entity"], c["value"] = _subject(form["entity"]), float(form["value"])
            ok = c["entity"] is not None and not (c["form"] == "value" and is_group(c["entity"]))
            if c["form"] == "bound":
                c["relation"] = form.get("relation")
                ok = ok and c["relation"] in ("above", "below")
        elif c["form"] == "comparison":
            c["a"], c["b"] = _subject(form["a"]), _subject(form["b"])
            c["relation"] = form.get("relation")
            ok = c["a"] is not None and c["b"] is not None and c["relation"] in ("higher", "lower") \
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
    if involves_group(form):
        return ["*"]
    if f in ("value", "bound"):
        return [form["entity"]]
    if f == "comparison":
        return [form["a"], form["b"]]
    return []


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
    if f in ("bound", "comparison") and involves_group(form):
        return _check_groups(form, view, min_group)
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
        ma, mb = _mean_var(with_f)[0], _mean_var(without)[0]
        diff = ma - mb
        t, df = _welch(with_f, without)
        reason = (f"mean {_v(ma, 2)} with {feat} (n={with_f[0]}) vs {_v(mb, 2)} without (n={without[0]}), "
                  f"{_t_text(t, df)}")
        if abs(t) < t_critical(df):
            return {"verdict": "inconclusive", "reason": reason + " (no clear difference)", "checkable": True,
                    "evidence": [], "n": n}
        return decided(diff > 0 if form["direction"] == "increases" else diff < 0, reason, view.evidence(feat), n)
    return {"verdict": "inconclusive", "reason": "cannot be checked against the results", "checkable": False,
            "evidence": [], "n": 0}


def _group(view, subject: str) -> tuple[int, float, float]:
    return view.group_stats(subject[len(GROUP):])[0]


def _t_one(st: tuple[int, float, float], v: float) -> tuple[float, float]:
    """One-sample t of a group's mean against a value, and its degrees of freedom."""
    mean, var = _mean_var(st)
    se = math.sqrt(var / st[0])
    if se == 0:
        return (math.copysign(math.inf, mean - v) if mean != v else 0.0), math.inf
    return (mean - v) / se, st[0] - 1


def _t_text(t: float, df: float) -> str:
    return f"t={t:.1f}" + (f", df={df:.1f}, needs |t| >= {t_critical(df):.2f}" if math.isfinite(df) else "")


def _check_groups(form: dict, view, min_group: int) -> dict:
    """A bound or a comparison with a group on at least one side: a t test at the 5 % level."""
    def inconclusive(reason: str, n: int) -> dict:
        return {"verdict": "inconclusive", "reason": reason, "checkable": True, "evidence": [], "n": n}

    def side(subject: str):
        """(statistics, constant, label): a group gives statistics, an entity a constant value."""
        if is_group(subject):
            st = _group(view, subject)
            return st, None, f"{subject[len(GROUP):]} (n={st[0]}, mean {_v(_mean_var(st)[0], 2) if st[0] else '-'})"
        got = view.value(subject)
        return None, (got[0] if got else None), f"{subject} ({_v(got[0]) if got else 'no reliable result'})"

    if form["form"] == "bound":
        st, _, label = side(form["entity"])
        if st[0] < min_group:
            return inconclusive(f"{label}: need {min_group} results", st[0])
        (t, df), higher = _t_one(st, form["value"]), form["relation"] == "above"
        ids = view.evidence(form["entity"][len(GROUP):])
        reason = f"{label} vs {_v(form['value'])}, {_t_text(t, df)}"
    else:
        (sa, ca, la), (sb, cb, lb) = side(form["a"]), side(form["b"])
        n = min(x[0] for x in (sa, sb) if x is not None)
        if (sa is None and ca is None) or (sb is None and cb is None):
            return inconclusive(f"{la} vs {lb}: a result is missing", 0)
        if n < min_group:
            return inconclusive(f"{la} vs {lb}: need {min_group} results per group", n)
        if sa is not None and sb is not None:
            t, df = _welch(sa, sb)
        elif sa is not None:
            t, df = _t_one(sa, cb)
        else:
            t, df = _t_one(sb, ca)
            t = -t
        higher = form["relation"] == "higher"
        ids = [i for s in (form["a"], form["b"]) if is_group(s) for i in view.evidence(s[len(GROUP):])]
        reason = f"{la} vs {lb}, {_t_text(t, df)}"
    if abs(t) < t_critical(df):
        return inconclusive(reason + " (no clear difference)", n if form["form"] == "comparison" else st[0])
    ok = t > 0 if higher else t < 0
    return {"verdict": "supported" if ok else "contradicted", "reason": reason, "checkable": True,
            "evidence": ids, "n": n if form["form"] == "comparison" else st[0]}


# ---------------------------------------------------------------------------------------------- verdict nodes
def latest_verdict(store, claim_id: str) -> Node | None:
    vid = store.r.hget(store._k("analyzer", "verdict"), claim_id)
    return store.get(vid) if vid else None


def record(store, c: Node, form: dict, result: dict, trigger: str, campaign_id: str | None = None) \
        -> tuple[Node | None, str | None]:
    """Write a verdict on a claim as a judgment (S3) when it differs from the latest one: JUDGES the claim,
    SUPPORTED_BY / CONTRADICTED_BY the observations it used; the previous verdict is kept in its data (the history
    of a claim is its verdicts in time order). Returns (the new verdict or None if unchanged, the previous one)."""
    prev = latest_verdict(store, c.id)
    prev_v = prev.data["verdict"] if prev is not None else None
    if prev is not None and prev_v == result["verdict"] and prev.data.get("form") == form:
        return None, prev_v
    j = judgment("verdict", "claim_check", c.id, f"Verdict on \"{c.text[:160]}\": {result['verdict']} "
                 f"({result['reason']})", "observation", None,
                 {"form": form, "verdict": result["verdict"], "reason": result["reason"],
                  "checkable": result["checkable"], "n": result.get("n", 0), "trigger": trigger,
                  "previous": prev_v},
                 campaign_id=campaign_id)
    store.add(j, {"claim": c.id, "verdict": result["verdict"], "previous": prev_v})
    store.link(j.id, c.id, "JUDGES", ANALYST)
    rel = {"supported": "SUPPORTED_BY", "contradicted": "CONTRADICTED_BY"}.get(result["verdict"])
    for oid in result["evidence"] if rel else []:
        if store.exists(oid):
            store.link(j.id, oid, rel, ANALYST, check=form.get("form"))
    store.r.hset(store._k("analyzer", "verdict"), c.id, j.id)
    return j, prev_v

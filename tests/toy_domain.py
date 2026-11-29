"""
A second, non-chemical domain for the tests of the domain interface (tests/test_generic_domain.py): alloy
compositions written as element-fraction pairs ("Fe70Ni30"), whose features are the elements they contain, and a
simulation that fails by diverging. Nothing in pgmem knows of it: it is plugged in by PGMEM_DOMAIN=toy_domain.
"""
from __future__ import annotations

import re

from pgmem.domain import Domain

_PAIR = re.compile(r"([A-Z][a-z]?)(\d+)")
_TOKEN = re.compile(r"\b(?:[A-Z][a-z]?\d+){2,}\b")
ELEMENTS = ("Fe", "Ni", "Cr", "Co", "Al", "Ti")


class Alloys(Domain):
    name = "alloys"
    workflow = "alloy design workflow"
    entity, entities = "alloy", "alloys"
    notation = "composition"
    feature = "element"
    quantity, unit = "yield_strength", "MPa"
    value_tolerance = 5.0
    comparison_margin = 1.0
    computation = "simulate_alloy"
    feature_names = tuple(e.lower() for e in ELEMENTS)
    default_goal = "find alloys with a high yield strength"

    def canonical(self, x: str) -> str:
        pairs = _PAIR.findall(str(x).strip())
        return "".join(f"{el}{n}" for el, n in sorted(pairs)) if pairs else str(x).strip()

    def valid(self, x: str) -> bool:
        pairs = _PAIR.findall(str(x))
        return bool(pairs) and all(el in ELEMENTS for el, _ in pairs) and sum(int(n) for _, n in pairs) == 100

    def entities_in(self, text: str) -> list[str]:
        return [self.canonical(t) for t in _TOKEN.findall(text or "") if self.valid(t)]

    def features(self, x: str) -> set[str]:
        return {el.lower() for el, _ in _PAIR.findall(str(x))} if self.valid(x) else set()

    def failure_class(self, message: str) -> str:
        return "diverged" if "diverg" in (message or "").lower() else "other"

    def entity_of(self, record: dict) -> str | None:
        used = record.get("used") if isinstance(record.get("used"), dict) else {}
        return used.get("composition")


DOMAIN = Alloys()

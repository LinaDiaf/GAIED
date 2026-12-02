"""
The domain interface: everything the memory needs to know about the scientific entities it stores. The rest of
pgmem (graph, retrieval, verification, analysis, prompts) is written against this interface only and contains no
knowledge of a particular science.

A domain is a module with a DOMAIN object (a subclass of Domain), chosen by PGMEM_DOMAIN (a module path, e.g.
"domains.chemistry" for the GAIED case study). Without PGMEM_DOMAIN the base Domain is used: entities are opaque
identifiers and have no features, which is enough for results, failures, coordination, episodes and statements;
only the feature nodes of the graph and the feature-based rules then stay empty.

What a domain provides:
  identity        canonical(x)  one spelling per entity (its node id in the graph); valid(x)  well-formed;
                  entities_in(text)  the entities written in a text; seed_of(agent)  the entity an agent starts from
  features        features(x)  the characteristic features of an entity (feature nodes of the graph);
                  feature_names  the closed vocabulary of features the LLM may name in a statement
  measurement     quantity, unit; value_tolerance, comparison_margin (when two values count as equal);
                  data_quality_issues(value, conditions)  what makes a result unreliable, from its own conditions
  failures        failure_class(message); invalid_class  the failure class meaning "the entity is not well-formed";
                  confirm_cause(fclass, spelling)  a deterministic confirmation of a failure's cause, if one exists
  provenance      computation  the Flowcept activity of a computation; entity_of(record)  the entity it used
  words           workflow, entity, entities, notation, feature: the nouns used in prompts and messages
  default_goal    the campaign goal of the case study, when PGMEM_GOAL is not set
  candidates      candidate_issue(x)  why an entity is not a candidate of the campaign's goal (None: it is)
"""
from __future__ import annotations

import importlib
import logging
import math
import os


class Domain:
    name = "generic"
    workflow = "scientific workflow"
    entity, entities = "entity", "entities"
    notation = "identifier"
    feature = "feature"
    quantity, unit = "value", ""
    value_tolerance = 0.0
    comparison_margin = 0.0
    computation: str | None = None
    invalid_class: str | None = None
    feature_names: tuple[str, ...] = ()
    default_goal = ""

    # ------------------------------------------------------------------ identity
    def canonical(self, x: str) -> str:
        return str(x).strip()

    def valid(self, x: str) -> bool:
        return bool(self.canonical(x))

    def entities_in(self, text: str) -> list[str]:
        return []

    def seed_of(self, agent: str) -> str | None:
        return None

    # ------------------------------------------------------------------ features
    def features(self, x: str) -> set[str]:
        return set()

    def features_named_in(self, text: str) -> set[str]:
        """Features a statement names in words ("trifluoromethyl group" names trifluoromethyl)."""
        low = (text or "").lower()
        return {f for f in self.feature_names if f.replace("_", " ") in low}

    def with_feature(self, f: str) -> str:
        """Words for the entities that have a feature, in messages to the agents."""
        return f"{self.entities} with the {self.feature} {f.replace('_', ' ')}"

    def candidate_issue(self, x: str) -> str | None:
        """Why an entity is not a candidate of the campaign's goal, or None (every entity is, by default)."""
        return None

    # ------------------------------------------------------------------ measurement and failures
    def data_quality_issues(self, value, conditions: dict) -> list[str]:
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return ["missing or non-finite value"]
        return []

    def failure_class(self, message: str) -> str:
        return "other"

    def confirm_cause(self, fclass: str, spelling: str) -> str | None:
        """The reason a failure's cause is confirmed by a deterministic check, or None."""
        return None

    # ------------------------------------------------------------------ provenance
    def entity_of(self, record: dict) -> str | None:
        """The entity a computation record of Flowcept used."""
        return None


def load(spec: str | None) -> Domain:
    if not spec:
        return Domain()
    domain = importlib.import_module(spec).DOMAIN
    if not isinstance(domain, Domain):
        raise TypeError(f"{spec}.DOMAIN is not a pgmem.domain.Domain")
    return domain


class _Configured:
    """The domain chosen by PGMEM_DOMAIN, loaded at its first use (a domain module imports this one to subclass
    Domain, so it cannot be loaded while this module is being imported)."""
    _domain: Domain | None = None

    def __getattr__(self, name: str):
        if self._domain is None:
            _Configured._domain = load(os.environ.get("PGMEM_DOMAIN"))
            logging.getLogger("pgmem").info("domain: %s", self._domain.name)
        return getattr(self._domain, name)


DOMAIN = _Configured()

"""Settings of the shared memory and of the analysis agent, read from the environment."""
from __future__ import annotations

import os
from dataclasses import dataclass

from .domain import DOMAIN

# off: no shared memory (original GAIED); basic: observations shared between agents and the per-entity lock (a plain
# shared cache); full: the five-space memory, written and read by the agents, with the analysis agent
MODES = ("off", "basic", "full")


@dataclass
class Config:
    mode: str = "off"
    namespace: str = "default"
    redis_host: str = "localhost"
    redis_port: int = 6379
    campaign_id: str | None = None
    goal: str = DOMAIN.default_goal         # the campaign goal, kept in the memory for the analysis agent
    promotion_k: int = 3                    # independent results needed to promote a generalization to S4
    embed_model: str = "nomic-embed-text"   # Ollama embedding model of the semantic channel
    embed_url: str = "http://localhost:11434"
    retrieval_limit: int = 5                # nodes per section of a prompt (prompt size, not a scientific rule)
    memory_queries: int = 2                 # rounds of query_memory questions allowed before deciding
    claim_ttl_s: int = 600                  # a per-entity lock left by a crashed agent expires after this
    analyzer_group: str = "analyzer"
    # components that the evaluation's ablations switch off (all on by default)
    guidance: bool = True                   # the analysis agent writes guidance (S5)
    gating: bool = True                     # retrieval leaves out, and marks, what the judgments found unreliable
    goal_check: bool = True                 # the analysis agent checks the agents' plans against the goal (LLM)
    # strategy advice (LLM, checked by code against the results): when an agent stagnates, and periodically for the
    # team once enough new results have arrived
    advice: bool = True
    advice_stagnation: int = 3              # consecutive iterations of an agent without improving its best result
    advice_every: int = 12                  # new reliable results between two reviews of the team's strategy (0: none)
    advice_min_results: int = 8             # reliable results of the team before any advice

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def full(self) -> bool:
        return self.mode == "full"

    @classmethod
    def from_env(cls) -> "Config":
        mode = os.environ.get("PGMEM_MODE", "off").strip().lower()
        if mode not in MODES:
            raise ValueError(f"PGMEM_MODE must be one of {MODES}, got {mode!r}")
        return cls(
            mode=mode,
            namespace=os.environ.get("PGMEM_NAMESPACE", "default"),
            redis_host=os.environ.get("REDIS_HOST", "localhost"),
            redis_port=int(os.environ.get("REDIS_PORT", "6379")),
            campaign_id=os.environ.get("FLOWCEPT_CAMPAIGN_ID"),
            goal=os.environ.get("PGMEM_GOAL", DOMAIN.default_goal),
            promotion_k=int(os.environ.get("PGMEM_PROMOTION_K", "3")),
            embed_model=os.environ.get("PGMEM_EMBED_MODEL", "nomic-embed-text"),
            embed_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
            guidance=_on("PGMEM_GUIDANCE"), gating=_on("PGMEM_GATING"), goal_check=_on("PGMEM_GOAL_CHECK"),
            advice=_on("PGMEM_ADVICE"),
            advice_stagnation=int(os.environ.get("PGMEM_ADVICE_STAGNATION", "3")),
            advice_every=int(os.environ.get("PGMEM_ADVICE_EVERY", "12")),
            advice_min_results=int(os.environ.get("PGMEM_ADVICE_MIN_RESULTS", "8")),
        )


def _on(name: str) -> bool:
    return os.environ.get(name, "1").strip().lower() not in ("0", "false", "no", "off")

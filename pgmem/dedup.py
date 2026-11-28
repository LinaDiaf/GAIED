"""
Paraphrased statements (claims topic): an agent restating, in other words, what the team already stated is merged
into the existing statement instead of becoming a second one.

Two statements are the same claim when they say the same thing about the same things. The embedding similarity
alone cannot decide it: "A has a higher ionization energy than B" and "B has a higher ionization energy than A", or a
statement and its negation, have almost the same embedding. So the decision is made in two steps:

  1. deterministic guards, all required: same epistemic status; the same molecules (named in the text or cited as
     evidence); the same motifs; the same numbers; the same negation; the same direction words (higher / lower...);
     for a comparison ("... than ..."), each side compared with the same side of the other statement;
  2. the semantic similarity of the texts (cosine of their embeddings) at least PGMEM_CLAIM_SIMILARITY.

What is merged is recorded in the existing statement's history (the paraphrase, its author, the similarity), so that
every merge can be audited; the statement and its verdict are not changed.
"""
from __future__ import annotations

import re

from .embeddings import cosine

NEGATION = {"not", "no", "never", "without", "cannot", "neither", "nor", "none"}
UP = {"increase", "increases", "increased", "increasing", "higher", "highest", "raise", "raises", "raised", "more",
      "greater", "greatest", "larger", "largest", "above", "exceed", "exceeds", "exceeding", "enhance", "enhances",
      "improve", "improves", "improved", "maximize", "maximizes", "stronger", "strongest"}
DOWN = {"decrease", "decreases", "decreased", "decreasing", "lower", "lowest", "reduce", "reduces", "reduced",
        "less", "smaller", "smallest", "below", "weaken", "weakens", "weaker", "weakest", "minimize", "minimizes",
        "drop", "drops"}
_COMPARISON = re.compile(r"\b(?:than|compared (?:to|with)|versus|vs\.?|relative to)\b", re.I)
_TOKEN = re.compile(r"[A-Za-z']+|\d+(?:\.\d+)?")


def numbers(text: str) -> frozenset:
    """The numbers written in a statement (ring-closure digits of SMILES are not words of their own)."""
    out = set()
    for tok in (text or "").split():
        tok = tok.strip(".,;:()[]{}\"'")
        try:
            out.add(round(float(tok), 3))
        except ValueError:
            continue
    return frozenset(out)


def words(text: str) -> set[str]:
    return {w.lower() for w in _TOKEN.findall(text or "")}


def polarity(text: str) -> tuple[bool, frozenset]:
    """Whether a statement is negated, and the directions it states (up, down)."""
    ws = words(text)
    negated = bool(ws & NEGATION) or "n't" in (text or "").lower()
    return negated, frozenset(d for d, vocab in (("up", UP), ("down", DOWN)) if ws & vocab)


def sides(text: str) -> tuple[str, str] | None:
    """The two sides of a comparison ("A ... than B"), or None."""
    parts = _COMPARISON.split(text or "", maxsplit=1)
    return (parts[0], parts[1]) if len(parts) == 2 else None


def signature(text: str, status: str, molecules, motifs) -> tuple:
    return (status, frozenset(molecules), frozenset(motifs), numbers(text), polarity(text), sides(text) is not None)


def same_claim(new: dict, old: dict, embed, threshold: float) -> float | None:
    """Similarity of two statements when they are the same claim, else None. `new` and `old` hold text, status,
    molecules and motifs; `embed(text)` returns a vector (None when no embedding model is available)."""
    if signature(new["text"], new["status"], new["molecules"], new["motifs"]) != \
            signature(old["text"], old["status"], old["molecules"], old["motifs"]):
        return None
    pairs = [(new["text"], old["text"])]
    a, b = sides(new["text"]), sides(old["text"])
    if a and b:                                  # each side with the same side: the order of a comparison counts
        pairs += [(a[0], b[0]), (a[1], b[1])]
    sims = []
    for x, y in pairs:
        vx, vy = embed(x), embed(y)
        if vx is None or vy is None:
            return None
        sims.append(cosine(vx, vy))
    return min(sims) if min(sims) >= threshold else None

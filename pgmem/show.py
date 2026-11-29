"""
Print what the shared memory holds: the nodes of each space completed with what the other spaces say about them,
and the relations by type.

    python -m pgmem.show                    namespace from PGMEM_NAMESPACE (default "default")
    python -m pgmem.show --json out.json    also export everything to a JSON file
"""
from __future__ import annotations

import argparse
import json
import os

from .goal import ranked
from .retrieval import describe
from .schema import SPACES
from .store import MemoryStore


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", default=os.environ.get("PGMEM_NAMESPACE", "default"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--limit", type=int, default=15)
    a = ap.parse_args(argv)
    s = MemoryStore.connect(os.environ.get("REDIS_HOST", "localhost"), int(os.environ.get("REDIS_PORT", "6379")),
                            a.namespace)
    print(s.goal_text() or "no campaign goal recorded", end="\n\n")
    print(f"namespace {a.namespace}: " + ", ".join(f"{c}={s.count(c)}" for c in SPACES))
    print("relations: " + ", ".join(f"{k}={v}" for k, v in sorted(s.graph.count_by_type().items())))
    print("\nS1 observations (best values first, then failures)")
    obs = s.all("S1")
    for o in ranked([o for o in obs if o.kind == "value"])[:a.limit] + [o for o in obs if o.kind == "failed"][:a.limit]:
        print(f"  {describe(s, o)}  tasks={len(o.prov)}  by {o.data.get('agent')}")
    titles = {"S2": "S2 experiences (attempts and statements)", "S3": "S3 judgments of the analysis agent",
              "S4": "S4 consolidated knowledge and procedures", "S5": "S5 guidance"}
    for sp, title in titles.items():
        print(f"\n{title}")
        for n in s.all(sp)[-a.limit * 2:]:
            extra = f"  delivered to {sorted(s.deliveries(n.id))}" if sp in ("S4", "S5") else ""
            print(f"  ({n.type}{':' + n.kind if n.kind else ''}) {describe(s, n)[:300]}{extra}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(s.export(), fh, indent=1, default=str)
        print(f"\nexported to {a.json}")


if __name__ == "__main__":
    main()

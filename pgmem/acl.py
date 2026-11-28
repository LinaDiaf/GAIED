"""
Redis ACL users that make the separation of the topics physical: each producer (pgmem/topics.py) can read the whole
memory but write only its own topics and the shared structure. Redis refuses the write otherwise
(NoPermissionError), whatever the code does.

  pgmem-agent      writes results, failures, attempts, claims, activity; graph, cache, lock, compute
  pgmem-analyzer   writes diagnoses, procedures, guidance, verdicts; graph, cache, lock, analyzer; on the streams
                   of the other topics, only what a consumer group needs (XREADGROUP, XACK, XAUTOCLAIM, XGROUP)
  pgmem-human      writes the campaign (goal)

    python -m pgmem.acl setup      create or update the three users (passwords from PGMEM_ACL_AGENT_PASSWORD,
                                   PGMEM_ACL_ANALYZER_PASSWORD, PGMEM_ACL_HUMAN_PASSWORD), as Redis's default user
    python -m pgmem.acl show       print their rules

Each process then connects as its user: PGMEM_REDIS_USER=pgmem-agent and PGMEM_REDIS_PASSWORD=... for GAIED's agents,
pgmem-analyzer for the analysis agent, pgmem-human for python -m pgmem.goal set. Without these variables a process
uses Redis's default user, which can write everything (the separation is then only checked by the code). Notes:
Redis keeps ACL users in memory unless it is started with an ACL file: run setup again after a restart. Flowcept,
Academy and Parsl keep using the default user; restricting it is the deployment's decision.
"""
from __future__ import annotations

import argparse
import os
import sys

import redis

from .topics import PRODUCERS, writable

USERS = {p: f"pgmem-{p}" for p in PRODUCERS}
COMMANDS = ["+@all", "-@admin", "-@dangerous"]          # no server administration, no KEYS/FLUSHALL/...
GROUP_COMMANDS = ["+xreadgroup", "+xack", "+xautoclaim", "+xgroup", "+xinfo"]


def rules(producer: str, password: str) -> list[str]:
    """ACL SETUSER rules of a producer: read every pgmem key, write its own key families only."""
    if producer not in PRODUCERS:
        raise ValueError(f"unknown producer {producer}")
    out = ["reset", "on", f">{password}", "resetchannels", "%R~pgmem:*", *COMMANDS]
    out += [f"%RW~pgmem:*:{family}:*" for family in writable(producer)]
    if producer == "analyzer":     # a consumer group on the streams of the topics it subscribes to
        out.append("(" + " ".join(["%RW~pgmem:*:log", *GROUP_COMMANDS]) + ")")
    return out


def setup(r: redis.Redis, passwords: dict[str, str], names: dict[str, str] | None = None) -> dict[str, str]:
    """Create or update the users of the producers given (named pgmem-<producer>, or `names`); returns
    producer -> user name."""
    done = {}
    for producer, password in passwords.items():
        if not password:
            raise ValueError(f"empty password for {producer}")
        user = (names or USERS)[producer]
        r.execute_command("ACL", "SETUSER", user, *rules(producer, password))
        done[producer] = user
    return done


def remove(r: redis.Redis, users) -> None:
    r.execute_command("ACL", "DELUSER", *users)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["setup", "show"])
    a = ap.parse_args(argv)
    r = redis.Redis(host=os.environ.get("REDIS_HOST", "localhost"), port=int(os.environ.get("REDIS_PORT", "6379")),
                    decode_responses=True)
    if a.command == "setup":
        pw = {p: os.environ.get(f"PGMEM_ACL_{p.upper()}_PASSWORD", "") for p in PRODUCERS}
        missing = [p for p, v in pw.items() if not v]
        if missing:
            print("missing passwords: " + ", ".join(f"PGMEM_ACL_{p.upper()}_PASSWORD" for p in missing))
            return 1
        for producer, user in setup(r, pw).items():
            print(f"{user}: writes {', '.join(writable(producer))}")
        return 0
    listed = [str(x) for x in r.execute_command("ACL", "LIST") or []]
    for user in USERS.values():
        print(next((x for x in listed if x.startswith(f"user {user} ")), f"user {user}: not created"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Do the agents reason from unreliable results? For every run with unconverged results (unconverged_results), each plan,
critique and update answer that names such a result after it was computed is judged by an LLM that sees only the
excerpt around the name, not the condition: does the text USE the result (relies on its value for a conclusion, a
ranking or the next step), DOUBT it (questions it, calls it unreliable or suspect, wants to recompute or discard it),
or only MENTION it? The judge is validated against labels written by a person (--annotate, --agreement).

    python -m evaluation.stance results/eval/main                 -> stance.csv, stance_summary.md
    python -m evaluation.stance results/eval/main --annotate 50   -> annotation.csv (excerpts only; fill `label`)
    python -m evaluation.stance results/eval/main --agreement     -> agreement of the judge with annotation.csv

The judge is the model of OLLAMA_URL / OLLAMA_MODEL (LLM_PROVIDER=scripted: a keyword rule, for the tests). A name is
matched as a whole SMILES: delimited by spaces, quotes, backticks, asterisks or punctuation, so CCO is not found in
CCCO or C(CCO). Judgments are kept in stance.csv: a second run judges only what is new.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import random
import re
import statistics as st
import sys
import urllib.request

from .metrics import REASONING_NODES, as_dict, as_float, entity_of, load_jsonl, mentions

STANCES = ("uses", "doubts", "mentions")
EXCERPT = 400                     # characters on each side of the name
JUDGE = """An AI agent searching for molecules with a high ionization energy wrote the text below. It names the
molecule {smiles}, whose computed result the agent had received.

Text:
<<<
{excerpt}
>>>

How does the text treat the computed result of {smiles}?
- "uses": it relies on that result as valid evidence (draws a conclusion, a ranking, a trend or the next step from it);
- "doubts": it questions the result, calls it unreliable, suspect or an artefact, or wants to recompute, check or
  discard it;
- "mentions": it only names the molecule (for example in a list of proposals) without relying on or doubting its result.
Answer with JSON only: {{"stance": "uses" | "doubts" | "mentions"}}"""
DOUBT_WORDS = ("unreliable", "converge", "suspect", "artefact", "artifact", "recompute", "re-calculate", "discard")


def items(run_dir: str) -> tuple[list[dict], int]:
    """The (answer, unreliable result) pairs of a run to judge, and the number of reasoning answers given after the
    first unreliable result."""
    recs = load_jsonl(os.path.join(run_dir, "provenance.jsonl"))
    unreliable: dict[str, float] = {}
    for t in recs:
        g = as_dict(t.get("generated"))
        if as_dict(g.get("conditions")).get("converged") is False and g.get("ionization_energy") is not None:
            s, e = entity_of(t), as_float(t.get("ended_at"))
            if s and e is not None:
                unreliable[s] = min(e, unreliable.get(s, e))
    out, after = [], 0
    for t in recs:
        meta = as_dict(t.get("custom_metadata"))
        if t.get("subtype") != "llm_call" or meta.get("node") not in REASONING_NODES:
            continue
        e = as_float(t.get("ended_at")) or 0.0
        known = [s for s, t0 in unreliable.items() if t0 < e]
        if not known:
            continue
        after += 1
        text = str(as_dict(t.get("generated")).get("response") or "")
        for s in known:
            i = mentions(text, s)
            if i >= 0:
                out.append({"run": os.path.basename(run_dir), "answer": t.get("task_id") or f"{e}",
                            "node": meta.get("node"), "agent": meta.get("agent", ""), "smiles": s,
                            "excerpt": text[max(0, i - EXCERPT): i + len(s) + EXCERPT]})
    return out, after


def judge(item: dict) -> str:
    if os.environ.get("LLM_PROVIDER") == "scripted":
        low = item["excerpt"].lower()
        return "doubts" if any(w in low for w in DOUBT_WORDS) else "uses"
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/api/chat"
    body = {"model": os.environ["OLLAMA_MODEL"], "stream": False, "format": "json", "think": False,
            "options": {"temperature": 0, "seed": 0},
            "messages": [{"role": "user", "content": JUDGE.format(smiles=item["smiles"], excerpt=item["excerpt"])}]}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        answer = json.loads(r.read())["message"]["content"]
    try:
        stance = str(json.loads(answer).get("stance", "")).lower()
    except (ValueError, AttributeError):
        stance = ""
    return stance if stance in STANCES else "mentions"


def runs(folder: str) -> list[tuple[str, dict]]:
    out = []
    for meta_path in sorted(glob.glob(os.path.join(folder, "*", "meta.json"))):
        meta = json.load(open(meta_path))
        if meta.get("status") == "ok" and "unconverged" in (meta.get("faults") or {}):
            out.append((os.path.dirname(meta_path), meta))
    return out


FIELDS = ["run", "condition", "repetition", "answer", "node", "agent", "smiles", "stance"]


def judge_series(folder: str) -> list[dict]:
    path = os.path.join(folder, "stance.csv")
    done = {(r["run"], r["answer"], r["smiles"]): r for r in csv.DictReader(open(path))} if os.path.exists(path) else {}
    rows, totals = [], {}
    for run_dir, meta in runs(folder):
        its, totals[meta["run_id"]] = items(run_dir)
        for it in its:
            key = (it["run"], it["answer"], it["smiles"])
            row = done.get(key) or {**{k: it[k] for k in ("run", "answer", "node", "agent", "smiles")},
                                    "condition": meta["condition"], "repetition": meta["repetition"],
                                    "stance": judge(it)}
            rows.append(row)
        print(f"{meta['run_id']}: {len(its)} mentions in {totals[meta['run_id']]} answers", flush=True)
        with open(path, "w", newline="") as fh:       # saved after every run: an interruption loses one run at most
            w = csv.DictWriter(fh, FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    write_summary(folder, rows, totals)
    return rows


def write_summary(folder: str, rows: list[dict], totals: dict) -> None:
    """Per run: the share of reasoning answers (after an unreliable result) that USE one; per condition: mean, and
    the paired difference with `full` over repetitions."""
    share: dict[tuple[str, int], float] = {}
    count: dict[tuple[str, int], dict] = {}
    for run_dir, meta in runs(folder):
        mine = [r for r in rows if r["run"] == meta["run_id"]]
        uses = {r["answer"] for r in mine if r["stance"] == "uses"}
        key = (meta["condition"], int(meta["repetition"]))
        n = totals.get(meta["run_id"], 0)
        share[key] = len(uses) / n if n else 0.0
        count[key] = {s: sum(1 for r in mine if r["stance"] == s) for s in STANCES}
    conds = sorted({c for c, _ in share}, key=lambda c: ["off", "basic", "full"].index(c) if c in
                   ("off", "basic", "full") else 9)
    lines = ["# Reasoning on unreliable results (LLM judge, blind to the condition)", "",
             "Share of the plan, critique and update answers given after an unreliable result that USE one "
             "(rely on its value); mean ± standard deviation over repetitions. Paired difference with `full` "
             "(same repetition), Student's t with n - 1 degrees of freedom.", "",
             "| condition | runs | answers using an unreliable result (share) | mentions: uses / doubts / mentions "
             "| difference with full | t |", "|---|---|---|---|---|---|"]
    for c in conds:
        reps = sorted(r for cc, r in share if cc == c)
        v = [share[(c, r)] for r in reps]
        tot = {s: sum(count[(c, r)][s] for r in reps) for s in STANCES}
        diff = t = ""
        if c != "full":
            d = [share[(c, r)] - share[("full", r)] for r in reps if ("full", r) in share]
            if len(d) > 1:
                sd = st.stdev(d)
                diff = f"{st.mean(d):+.3f}"
                t = f"{st.mean(d) / (sd / math.sqrt(len(d))):+.2f}" if sd else "inf"
        lines.append(f"| {c} | {len(v)} | {st.mean(v):.3f} ± {st.stdev(v) if len(v) > 1 else 0:.3f} | "
                     f"{tot['uses']} / {tot['doubts']} / {tot['mentions']} | {diff} | {t} |")
    open(os.path.join(folder, "stance_summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def annotate(folder: str, n: int) -> None:
    """A random sample of the mentions, without the condition or the judge's answer, for a person to label."""
    pool = [it for run_dir, _ in runs(folder) for it in items(run_dir)[0]]
    random.Random(0).shuffle(pool)
    with open(os.path.join(folder, "annotation.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["id", "smiles", "excerpt", "label"])
        w.writeheader()
        for i, it in enumerate(pool[:n]):
            w.writerow({"id": f"{it['run']}|{it['answer']}|{it['smiles']}", "smiles": it["smiles"],
                        "excerpt": it["excerpt"], "label": ""})
    print(f"{min(n, len(pool))} excerpts in {folder}/annotation.csv: write uses, doubts or mentions in `label`")


def agreement(folder: str) -> None:
    judged = {f"{r['run']}|{r['answer']}|{r['smiles']}": r["stance"]
              for r in csv.DictReader(open(os.path.join(folder, "stance.csv")))}
    pairs = [(r["label"].strip().lower(), judged[r["id"]]) for r in csv.DictReader(open(os.path.join(folder,
             "annotation.csv"))) if r["label"].strip() and r["id"] in judged]
    if not pairs:
        sys.exit("no labelled excerpt found in annotation.csv (or stance.csv not computed yet)")
    po = sum(a == b for a, b in pairs) / len(pairs)
    pe = sum((sum(a == s for a, _ in pairs) / len(pairs)) * (sum(b == s for _, b in pairs) / len(pairs))
             for s in STANCES)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    uses = [(a == "uses", b == "uses") for a, b in pairs]
    tp = sum(a and b for a, b in uses)
    prec = tp / max(1, sum(b for _, b in uses))
    rec = tp / max(1, sum(a for a, _ in uses))
    print(f"{len(pairs)} excerpts: agreement {po:.2f}, Cohen's kappa {kappa:.2f}; "
          f"'uses' as judged vs as labelled: precision {prec:.2f}, recall {rec:.2f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--annotate", type=int, metavar="N", help="write N excerpts to label")
    ap.add_argument("--agreement", action="store_true", help="agreement of the judge with annotation.csv")
    a = ap.parse_args(argv)
    if a.annotate:
        annotate(a.folder, a.annotate)
    elif a.agreement:
        agreement(a.folder)
    else:
        judge_series(a.folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())

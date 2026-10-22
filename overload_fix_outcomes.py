#!/usr/bin/env python3
"""overload_fix_outcomes.py — run-outcome / trajectory-health tables with the
post-overload-fix re-run (run_20) added as a third arm.

Three arms, all over the SAME 1897 mutants (Chart 499, Cli 506, Csv 182,
Lang 710):

  base    google/gemma-3-12b-it, the paired run  (Chart/Cli/Csv run_2, Lang run_5)
  SFT     navbench-gemma3-12b-sft, run_1
  run20   google/gemma-3-12b-it re-run after the tool-layer overload fix
          (*_results_overload_fix, run_20)

Three tables:

  T2  terminal outcome per project     -- truncated_at_cap, no_cov(empty),
                                          earlyDONE, mean iterations
  T3  run-class taxonomy               -- ok / ok+loop / ok+format-violation vs
                                          the ways a run ends with no coverage
  T4  tool-call outcome ledger         -- how the get_method_definition calls
                                          resolved, plus loop and slop rates

SOURCES, and why they differ
----------------------------
All three tables read the reconstructed trajectories (data/trajectories/{proj}.jsonl.gz for
base+SFT, data/trajectories/run20/{proj}.jsonl.gz for run20). T2 reproduces the
published base/SFT columns exactly.

T4 here is trajectory-counted for all three arms, so the three columns are
internally consistent. Its base/SFT numbers do NOT equal the published ones --
those were counted off the raw experiment_log_*.txt files, and *_results_new
plus all but the no-coverage subset of *_results_nav run_1 have since been
deleted, so that recipe cannot be re-run. The split that moves is
repeat-blocked vs no-body/overload (the two sources disagree on how to label a
blocked call to a method that has no body); totals and the success rate agree.
Read the run20 column against the base column printed HERE, not against the
published one.

T3's class rules are reconstructed (the original classifier is not in the repo);
they land within ~1% of the published base/SFT columns on every class, and all
three arms use identical rules.

Usage:  python overload_fix_outcomes.py
"""
from __future__ import annotations

import collections
import gzip
import json
import os
import statistics

PROJECTS = ("Chart", "Cli", "Csv", "Lang")
BASE_RUN = {"Chart": 2, "Cli": 2, "Csv": 2, "Lang": 5}
PENDING = "PENDING COVERAGE (fetched but no COVERAGE block yet)"
ARMS = ("base", "SFT", "run20")


# --------------------------------------------------------------- trajectories
def trajectories(dirpath, run=None, model=None):
    for proj in PROJECTS:
        path = f"{dirpath}/{proj}.jsonl.gz"
        if not os.path.exists(path):
            continue
        for line in gzip.open(path, "rt"):
            t = json.loads(line)
            if run is not None and t["run"] != run:
                continue
            if model is not None and t["model"] != model:
                continue
            yield t


def features(t: dict) -> dict:
    """Per-run facts both taxonomies need."""
    o, steps = t["outcome"], t["steps"]
    obs = collections.Counter(ob["status"] for s in steps for ob in s["observations"])
    return {
        "proj": t["project"],
        "terminal": o["terminal"],
        "iters": o["iterations"],
        "calls": o["tool_calls"],
        "loop": o["max_loop_len"],
        "violations": o["protocol_violations"],
        "slop": o["slop_steps"],
        "steps": len(steps),
        "obs": obs,
        # DONE emitted while the prompt still showed un-covered fetched methods
        "early_done": any(s["emitted"]["done"] and not s["emitted"]["coverage_blocks"]
                          and PENDING in (s["user_message"] or "") for s in steps),
        "assembled": o["terminal"] in ("clean_done", "truncated_at_cap"),
    }


def load_arms() -> dict:
    return {
        "base": [features(t) for t in
                 trajectories("data/trajectories", model="google/gemma-3-12b-it")],
        "SFT": [features(t) for t in
                trajectories("data/trajectories", model="navbench-gemma3-12b-sft")],
        "run20": [features(t) for t in
                  trajectories("data/trajectories/run20", run=20)],
    }


def pct(n, d):
    return f"{100 * n / d:.1f}%" if d else "-"


# ------------------------------------------------------------------------ T2
def table2(arms: dict) -> None:
    print("=" * 92)
    print("T2  TERMINAL OUTCOME  (one row = one arm x project; N mutants identical "
          "across arms)")
    print("=" * 92)
    print(f"{'Project':<9}{'Model':<8}{'N':>6}{'truncated_at_cap':>20}"
          f"{'no_cov (empty)':>18}{'earlyDONE':>12}{'iters':>8}")
    print("-" * 92)
    for proj in list(PROJECTS) + ["ALL"]:
        for arm in ARMS:
            sel = [r for r in arms[arm] if proj == "ALL" or r["proj"] == proj]
            if not sel:
                continue
            n = len(sel)
            c = collections.Counter(r["terminal"] for r in sel)
            tr, ne = c["truncated_at_cap"], c["no_coverage_empty"]
            ed = sum(r["early_done"] for r in sel)
            print(f"{proj:<9}{arm:<8}{n:>6}"
                  f"{f'{tr} ({pct(tr, n)})':>20}"
                  f"{f'{ne} ({pct(ne, n)})':>18}"
                  f"{pct(ed, n):>12}"
                  f"{statistics.mean(r['iters'] for r in sel):>8.1f}")
        print("-" * 92)


# ------------------------------------------------------------------------ T3
# Priority chain. A run either assembled method_coverage or it did not; within
# each side the first matching rule wins, so the classes partition N.
CLASSES = [
    "ok",
    "ok · with loop",
    "ok · format violation",
    "fetched, no coverage emitted",
    "loop · no output",
    "never resolved any method",
    "blocked out · no output",
    "crashed / no terminal state",
]


def classify(r: dict) -> str:
    if r["assembled"]:
        if r["violations"]:                 # model wrote the tool's turn itself
            return "ok · format violation"
        if r["loop"] >= 3:                  # >=3 identical consecutive call sets
            return "ok · with loop"
        return "ok"
    if r["terminal"] == "crashed":
        return "crashed / no terminal state"
    if not r["obs"].get("ok"):              # never got a single method body back
        return "never resolved any method"
    if r["loop"] >= 3:
        return "loop · no output"
    if r["obs"].get("blocked") and not any(
            r["obs"].get(k) for k in ("no_body", "overloaded")):
        return "blocked out · no output"
    return "fetched, no coverage emitted"


def table3(arms: dict) -> None:
    counts = {a: collections.Counter(classify(r) for r in arms[a]) for a in ARMS}
    ns = {a: len(arms[a]) for a in ARMS}
    print()
    print("=" * 92)
    print("T3  RUN CLASS  (priority chain; classes partition N)")
    print("=" * 92)
    print(f"{'Class':<32}" + "".join(f"{a:>10}{'%':>8}" for a in ARMS))
    print("-" * 92)
    for cls in CLASSES:
        print(f"{cls:<32}" + "".join(
            f"{counts[a][cls]:>10}{pct(counts[a][cls], ns[a]):>8}" for a in ARMS))
    print("-" * 92)
    prod = {a: sum(1 for r in arms[a] if r["assembled"]) for a in ARMS}
    print(f"{'produced coverage':<32}" + "".join(
        f"{prod[a]:>10}{pct(prod[a], ns[a]):>8}" for a in ARMS))


# ------------------------------------------------------------------------ T4
def table4(arms: dict) -> None:
    print()
    print("=" * 92)
    print("T4  TOOL-CALL OUTCOME  (counted from trajectories)")
    print("=" * 92)
    print(f"{'Outcome':<38}" + "".join(f"{a:>10}{'%':>8}" for a in ARMS))
    print("-" * 92)
    tot = {a: sum(r["calls"] for r in arms[a]) for a in ARMS}
    obs = {a: collections.Counter() for a in ARMS}
    for a in ARMS:
        for r in arms[a]:
            obs[a].update(r["obs"])
    print(f"{'total calls':<38}" + "".join(f"{tot[a]:>10}{'—':>8}" for a in ARMS))
    for label, key in (("succeeded — body returned", "ok"),
                       ("repeat-blocked — already refused", "blocked"),
                       ("no body found", "no_body"),
                       ("overload hint returned", "overloaded")):
        print(f"{label:<38}" + "".join(
            f"{obs[a][key]:>10}{pct(obs[a][key], tot[a]):>8}" for a in ARMS))
    loop3 = {a: sum(1 for r in arms[a] if r["loop"] >= 3) for a in ARMS}
    print(f"{'runs with a >=3 identical-call streak':<38}" + "".join(
        f"{loop3[a]:>10}{pct(loop3[a], len(arms[a])):>8}" for a in ARMS))
    slop = {a: sum(r["slop"] for r in arms[a]) / sum(r["steps"] for r in arms[a])
            for a in ARMS}
    print(f"{'slop step rate':<38}" + "".join(
        f"{'':>10}{100 * slop[a]:>7.1f}%" for a in ARMS))


def main() -> int:
    arms = load_arms()
    for a in ARMS:
        if not arms[a]:
            print(f"!! no trajectories for arm {a}")
            return 1
    table2(arms)
    table3(arms)
    table4(arms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""score_sbfl.py -- Top-k / MRR for the GZoltar Ochiai baseline (data/sbfl/).

The no-LLM counterpart to score_suspects.py, and deliberately scored the same way
so the two tables can sit side by side: ground truth comes from
score_suspects.faulty_methods (diff hunk headers + callgraph span mapping) and
methods are matched with score_suspects.bare, so any change to how the LLM arms
define a hit changes this table identically.

Two arms, differing ONLY in which tests count as failing:

  first-fail   failing = failed_tests[0] of <P>_test_def.json -- the ONE test the
               coverage agent reconstructs (run_main.py:70, fl_agent.py:407) --
               plus every passing test.  This is the arm comparable to the LLM,
               because it is built from the evidence the LLM actually had.
  all-trigger  failing = every Defects4J trigger test.  Strictly more evidence
               than the LLM gets; reported only as the upper reference.

and two score columns per arm (see plan.md): ochiai_max_line (line-granularity
Ochiai aggregated per method by max) and ochiai_method (GZoltar's own method
granularity).  Ranks use WORST-rank tie handling -- with a single failing test a
large block of methods ties, and taking the best position inside a tie would hand
the faulty method credit it did not earn.

CEILING.  Ochiai can only rank a method the failing test executed; anything else
scores 0.  'covered' below is the fraction of bugs where the faulty method is in
the failing test's slice at all, and no Top-k can exceed it.

    python score_sbfl.py [--project Lang] [--k 1,3,5,10] [--csv out.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from score_suspects import bare, faulty_methods

ARMS = {"first-fail": "ochiai_methods_firstfail.csv",
        "all-trigger": "ochiai_methods.csv"}
COLS = ("ochiai_max_line", "ochiai_method")
RANKCOL = {"ochiai_max_line": "rank_max_line", "ochiai_method": "rank_method"}


def hit(rows: list[dict], truth: set, col: str) -> tuple[int | None, float]:
    """Worst-case rank of the best-placed faulty method, and its score."""
    best_rank, best_score = None, 0.0
    for r in sorted(rows, key=lambda r: int(r[RANKCOL[col]])):
        if bare(r["outer_method"]) in truth:
            return int(r[RANKCOL[col]]), float(r[col])
    return best_rank, best_score


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default="Lang")
    ap.add_argument("--k", default="1,3,5,10")
    ap.add_argument("--csv", default="")
    args = ap.parse_args()
    ks = [int(x) for x in args.k.split(",") if x.strip()]

    gt = faulty_methods(args.project)
    pdir = Path(f"data/sbfl/{args.project}")
    if not pdir.is_dir():
        print(f"no {pdir} -- run gzoltar_ochiai.py first", file=sys.stderr)
        return 1

    per_bug: dict[str, dict] = {}
    for bugdir in sorted(pdir.glob("*b"), key=lambda p: int(p.name.split("-")[1][:-1])):
        bug = bugdir.name.split("-")[1][:-1]
        truth = gt.get(bug, {}).get("keys")
        if not truth:
            continue
        rec: dict = {}
        for arm, fname in ARMS.items():
            f = bugdir / fname
            if not f.exists():
                continue
            rows = list(csv.DictReader(open(f)))
            rec[arm] = {c: hit(rows, truth, c) for c in COLS}
            meta = bugdir / ("meta_firstfail.json" if arm == "first-fail" else "meta.json")
            if meta.exists():
                m = json.load(open(meta))
                rec[arm]["n_fail"] = m.get("n_fail")
        if rec:
            per_bug[bug] = rec

    if not per_bug:
        print("no scored bugs with ground truth", file=sys.stderr)
        return 1

    # ---- per-bug table (first-fail arm, the comparable one)
    print(f"{args.project}: {len(per_bug)} bugs with ground truth\n")
    print(f"{'bug':>5} | {'first-fail max_line':>20} {'score':>7} | "
          f"{'first-fail method':>18} | {'all-trigger max_line':>20}")
    for bug, rec in sorted(per_bug.items(), key=lambda kv: int(kv[0])):
        ff = rec.get("first-fail", {})
        at = rec.get("all-trigger", {})
        a = ff.get("ochiai_max_line", (None, 0.0))
        b = ff.get("ochiai_method", (None, 0.0))
        c = at.get("ochiai_max_line", (None, 0.0))
        print(f"{bug:>5} | {str(a[0]):>20} {a[1]:7.4f} | {str(b[0]):>18} | {str(c[0]):>20}")

    # ---- summary
    print(f"\n{'arm':<12} {'score column':<17} " +
          "  ".join(f"Top-{k:<2}" for k in ks) + "   MRR    covered")
    rows_csv = []
    for arm in ARMS:
        for col in COLS:
            hits = [rec[arm][col] for rec in per_bug.values() if arm in rec]
            n = len(hits)
            if not n:
                continue
            covered = sum(1 for r, s in hits if r is not None and s > 0)
            tk = {k: sum(1 for r, s in hits if r is not None and s > 0 and r <= k)
                  for k in ks}
            mrr = sum(1 / r for r, s in hits if r is not None and s > 0) / n
            cells = "  ".join(f"{tk[k]:>2}/{n} ({tk[k]/n:4.0%})" for k in ks)
            print(f"{arm:<12} {col:<17} {cells}   {mrr:.3f}  {covered}/{n} ({covered/n:.0%})")
            rows_csv.append(dict(project=args.project, arm=arm, column=col, n=n,
                                 mrr=round(mrr, 4), covered=covered,
                                 **{f"top{k}": tk[k] for k in ks}))
    print("\ncovered = faulty method executed by the failing test at all; "
          "no Top-k can exceed it.")
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_csv[0]))
            w.writeheader()
            w.writerows(rows_csv)
        print("wrote", args.csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())

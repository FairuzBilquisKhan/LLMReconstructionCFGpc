#!/usr/bin/env python3
"""score_fl.py — score the Stage-2 fault-localization agent (fl_agent.py).

Two arms, same bugs:
    features     the FL agent given the Stage-1 coverage feature table
    no_features  identical agent, same stack trace and tool, empty evidence
The difference between them is the experiment: does predicted coverage help
fault localization?

Ground truth: faulty methods from the faulty_lines.json diff hunk headers
(reused from score_suspects). A hit = any faulty method in the top-k, the
standard FL convention.

Reported alongside every number:
  CEILING   the faulty method is only in the Stage-1 candidate set for some
            instances; the features arm cannot exceed that, and it is printed.
  reached   did the FL agent itself fetch the faulty method's body during
            Stage 2 (it may fetch beyond the candidate set)

    python score_fl.py
    python score_fl.py --mutated          # ~630 mutants, both targets

--mutated scores the per-mutant arms (data/fl_mut/*) against TWO ground truths,
printed as two independent reports:

  bug target        the Defects4J faulty method -- the same label the unmutated
                    arm uses, so the two are directly comparable
  mutation target   the method PIT actually mutated (mutant_labels.py)

They are not independent of each other: PIT mutated a method the real fix also
touches for ~36% of Lang mutants, and that overlap is printed. Mutants whose
mutation site resolves to no callgraph method (inner classes the callgraph does
not carry) are dropped from the mutation report and counted, never scored as
misses.

Instances are NOT independent either -- ~630 mutants come from 58 bugs, so the
per-mutant n inflates significance. A per-bug-clustered view is printed
alongside so the paired tests are not read as n=630 worth of evidence.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import sys

import numpy as np
from scipy import stats as sps

from score_suspects import faulty_methods, bare


def load_arm(d: str, gt: dict, mut_gt: dict | None = None,
             target: str = "bug") -> list[dict]:
    """One row per instance. The instance key is the bug number for the unmutated
    arms and the mutant id for --mutated; `target` picks which ground truth the
    row carries, so the whole report below is target-agnostic."""
    rows = []
    for f in glob.glob(f"{d}/*.json"):
        r = json.load(open(f))
        key = str(r.get("bug", ""))
        mutated = bool(r.get("mutated"))
        bug = (key.split("_", 1)[0] if mutated else key).partition("-")[2]
        if bug not in gt:
            continue
        if target == "mutation":
            truth = (mut_gt or {}).get(key, {}).get("keys") or set()
            if not truth:
                continue          # unresolvable site: excluded, not a miss
        else:
            truth = gt[bug]["keys"]
        rk = r.get("ranking") or {}
        suspects = [s for s in (rk.get("suspects") or []) if s.get("method")]
        fetched = set()
        for st in r.get("steps") or []:
            for a in st.get("actions") or []:
                nm = (a.get("args") or {}).get("method_name", "")
                if nm:
                    fetched.add(bare(nm))
        rows.append({
            "bug": key if mutated else bug, "host_bug": bug,
            "suspects": suspects, "confidence": rk.get("confidence"),
            "iterations": r.get("iterations", 0),
            "n_features": r.get("n_features_given", 0),
            "trace_source": r.get("trace_source", "bug"),
            "fetched": fetched, "truth": truth,
        })
    return rows


def candidate_ceiling(csv_path: str, gt: dict, mutated: bool = False,
                      target: str = "bug") -> dict[str, bool]:
    """{instance: the target method is present in the Stage-1 candidate set}

    In mutated mode the label columns are read straight out of the table rather
    than re-derived, so the ceiling can never drift from the evidence the agent
    was actually shown."""
    if mutated:
        col = "label_mutated" if target == "mutation" else "label_faulty"
        per: dict[str, bool] = {}
        try:
            with open(csv_path) as fh:
                for r in csv.DictReader(fh):
                    if target == "mutation" and r.get("mut_label_source") == "none":
                        continue
                    per[r["bug"]] = per.get(r["bug"], False) or r.get(col) == "1"
        except FileNotFoundError:
            return {}
        return per
    per_s = collections.defaultdict(set)
    try:
        with open(csv_path) as fh:
            for r in csv.DictReader(fh):
                per_s[r["bug"].partition("-")[2]].add(bare(r["method"]))
    except FileNotFoundError:
        return {}
    return {b: bool(v & gt[b]["keys"]) for b, v in per_s.items() if b in gt}


def rank_of_hit(suspects, truth, k=5):
    for i, s in enumerate(suspects[:k], 1):
        if bare(s["method"]) in truth:
            return i
    return None


def fmt(x, w=9, pct=True):
    if x != x:
        return " " * (w - 3) + "n/a"
    return f"{x:>{w}.1%}" if pct else f"{x:>{w}.3f}"


def report(arms: dict, ceil: dict, title: str, note: str = "",
           cluster: bool = False, raw: bool = False) -> None:
    """Every table below reads `truth` off the row, so it is identical for the
    bug target, the mutation target and the unmutated arm."""
    shared = set.intersection(*[{r["bug"] for r in rows} for rows in arms.values()]) \
        if len(arms) > 1 else {r["bug"] for r in list(arms.values())[0]}
    if not shared:
        print(f"\n{title}: no instances shared by all arms")
        return
    n_ceil = sum(1 for b in shared if ceil.get(b))
    print("\n" + "#" * 84)
    print(f"# {title} | instances scored: {len(shared)}")
    if note:
        print(f"# {note}")
    print("#" * 84)
    if ceil:
        print(f"CEILING: the target method is in the Stage-1 candidate set for "
              f"{n_ceil}/{len(shared)} ({n_ceil/len(shared):.0%})")

    print("\n" + "=" * 84)
    print("TABLE 1 — LOCALIZATION")
    print("=" * 84)
    print(f"{'arm':16}{'n':>5}{'Top-1':>9}{'Top-3':>9}{'Top-5':>9}{'MRR':>9}"
          f"{'iters':>7}{'jdk':>6}{'testcls':>9}")
    print("-" * 84)
    hits, mrrs = {}, {}
    for tag, rows in arms.items():
        rows = [r for r in rows if r["bug"] in shared]
        n = len(rows)
        rk = [rank_of_hit(r["suspects"], r["truth"]) for r in rows]
        hits[tag] = {r["bug"]: x is not None for r, x in zip(rows, rk)}
        mrrs[tag] = {r["bug"]: (1 / x if x else 0.0) for r, x in zip(rows, rk)}
        c1 = sum(1 for x in rk if x == 1)
        c3 = sum(1 for x in rk if x and x <= 3)
        c5 = sum(1 for x in rk if x)
        print(f"{tag:16}{n:>5}"
              + (f"{c1:>9}{c3:>9}{c5:>9}" if raw else
                 f"{fmt(c1/n)}{fmt(c3/n)}{fmt(c5/n)}")
              + f"{fmt(sum(1/x for x in rk if x)/n, 9, False)}"
              f"{sum(r['iterations'] for r in rows)/n:>7.1f}"
              f"{sum(1 for r in rows for x in r['suspects'] if x['method'].startswith(('java.','javax.','sun.','jdk.'))):>6}"
              f"{sum(1 for r in rows for x in r['suspects'] if bare(x['method'])[0].endswith(('test','tests'))):>9}")

    if ceil:
        print("\n" + "=" * 84)
        print("TABLE 2 — CONDITIONED ON THE STAGE-1 CANDIDATE SET")
        print("=" * 84)
        print(f"{'arm':16}{'n(in set)':>11}{'Top-1':>9}{'Top-3':>9}{'Top-5':>9}"
              f"{'n(not in)':>11}{'Top-3':>9}{'Top-5':>9}")
        print("-" * 84)
        for tag, rows in arms.items():
            ins = [r for r in rows if r["bug"] in shared and ceil.get(r["bug"])]
            out = [r for r in rows if r["bug"] in shared and not ceil.get(r["bug"])]

            def cnt(rs, k):
                return sum(1 for r in rs
                           if (x := rank_of_hit(r["suspects"], r["truth"])) and x <= k)

            def top(rs, k):
                return cnt(rs, k) / len(rs) if rs else float("nan")
            if raw:
                print(f"{tag:16}{len(ins):>11}{cnt(ins,1):>9}{cnt(ins,3):>9}"
                      f"{cnt(ins,5):>9}{len(out):>11}{cnt(out,3):>9}{cnt(out,5):>9}")
            else:
                print(f"{tag:16}{len(ins):>11}{fmt(top(ins,1))}{fmt(top(ins,3))}"
                      f"{fmt(top(ins,5))}{len(out):>11}{fmt(top(out,3))}{fmt(top(out,5))}")
        print("  Stage 2 CAN look beyond the candidate set with its own tool calls,")
        print("  so the right-hand column is not structurally zero.")

    print("\n" + "=" * 84)
    print("TABLE 3 — DID STAGE 2 FETCH THE TARGET METHOD?")
    print("=" * 84)
    print(f"{'arm':16}{'reached':>10}{'Top-5 | reached':>18}{'Top-5 | not':>14}")
    print("-" * 84)
    for tag, rows in arms.items():
        rows = [r for r in rows if r["bug"] in shared]
        rch = [r for r in rows if r["fetched"] & r["truth"]]
        nrc = [r for r in rows if not (r["fetched"] & r["truth"])]

        def n5(rs):
            return sum(1 for r in rs if rank_of_hit(r["suspects"], r["truth"]))

        def top5(rs):
            return n5(rs) / len(rs) if rs else float("nan")
        if raw:
            print(f"{tag:16}{len(rch):>10}{n5(rch):>10}/{len(rch):<7}"
                  f"{n5(nrc):>6}/{len(nrc):<7}")
        else:
            print(f"{tag:16}{fmt(len(rch)/len(rows),10)}{fmt(top5(rch),18)}"
                  f"{fmt(top5(nrc),14)}")

    if cluster:
        # Mutants from one bug share a codebase, a failing test and usually a
        # ranking, so treating them as independent inflates n ~11x. Averaging
        # within bug first is the honest unit.
        print("\n" + "=" * 84)
        print("TABLE 3b — CLUSTERED BY HOST BUG (mutant Top-5 averaged within bug)")
        print("=" * 84)
        print(f"{'arm':16}{'bugs':>6}{'mean Top-3':>12}{'mean Top-5':>12}"
              f"{'mean MRR':>10}")
        print("-" * 84)
        for tag, rows in arms.items():
            rows = [r for r in rows if r["bug"] in shared]
            per = collections.defaultdict(list)
            for r in rows:
                x = rank_of_hit(r["suspects"], r["truth"])
                per[r["host_bug"]].append((1.0 if x and x <= 3 else 0.0,
                                           1.0 if x else 0.0, 1 / x if x else 0.0))
            t3 = [sum(a for a, _, _ in v) / len(v) for v in per.values()]
            t5 = [sum(b for _, b, _ in v) / len(v) for v in per.values()]
            mr = [sum(c for _, _, c in v) / len(v) for v in per.values()]
            print(f"{tag:16}{len(per):>6}{fmt(sum(t3)/len(t3),12)}"
                  f"{fmt(sum(t5)/len(t5),12)}{fmt(sum(mr)/len(mr),10,False)}")

    if len(arms) > 1:
        tags = list(arms)
        print("\n" + "=" * 84)
        print("TABLE 4 — PAIRED (same instances; McNemar on Top-5)")
        print("=" * 84)
        print(f"{'comparison':34}{'b':>4}{'c':>4}{'chi2':>8}{'p':>8}{'dMRR':>9}{'95% CI':>19}")
        print("-" * 84)
        for i, x in enumerate(tags):
            for y in tags[i + 1:]:
                ks = sorted(shared)
                b = sum(1 for k in ks if hits[x][k] and not hits[y][k])
                c = sum(1 for k in ks if hits[y][k] and not hits[x][k])
                chi = ((abs(b - c) - 1) ** 2 / (b + c)) if (b + c) else float("nan")
                pv = float(sps.chi2.sf(chi, 1)) if chi == chi else float("nan")
                d = np.array([mrrs[x][k] - mrrs[y][k] for k in ks])
                if d.size > 1 and not np.allclose(d, d[0]):
                    r = sps.bootstrap((d,), np.mean, n_resamples=5000, method="BCa",
                                      random_state=0)
                    ci = f"[{r.confidence_interval.low:+.3f},{r.confidence_interval.high:+.3f}]"
                else:
                    ci = "n/a"
                print(f"{x + ' vs ' + y:34}{b:>4}{c:>4}"
                      f"{(f'{chi:>8.2f}' if chi == chi else '     n/a')}"
                      f"{(f'{pv:>8.3f}' if pv == pv else '     n/a')}"
                      f"{d.mean():>+9.3f}{ci:>19}")
        print("  b = first arm hits & second misses; c = the reverse.")
        if cluster:
            print("  NOTE: these p-values assume independent instances. Mutants are")
            print("  not independent — Table 5 is the one to quote.")

            # Table 5: the honest test. Collapse each host bug to its mean Top-5
            # first, then pair on bugs. This is the only version whose n matches
            # the number of things that actually vary independently, and it does
            # change conclusions: features vs none is p=0.013 above and p=0.074
            # here on the bug target.
            print("\n" + "=" * 84)
            print("TABLE 5 — CLUSTER-CORRECT (per-bug mean Top-5, paired on host bugs)")
            print("=" * 84)
            print(f"{'comparison':34}{'dTop-5':>9}{'Wilcoxon':>10}{'t-test':>9}"
                  f"{'95% CI':>20}{'disc':>6}")
            print("-" * 84)
            per = {}
            for tag, rows in arms.items():
                acc = collections.defaultdict(list)
                for r in rows:
                    if r["bug"] not in shared:
                        continue
                    x = rank_of_hit(r["suspects"], r["truth"])
                    acc[r["host_bug"]].append(1.0 if x else 0.0)
                per[tag] = {b: float(np.mean(v)) for b, v in acc.items()}
            bugs = sorted(set.intersection(*[set(v) for v in per.values()]))
            for i, x in enumerate(tags):
                for y in tags[i + 1:]:
                    d5 = np.array([per[x][b] - per[y][b] for b in bugs])
                    nz = d5[d5 != 0]
                    w = float(sps.wilcoxon(nz).pvalue) if nz.size else float("nan")
                    tt = float(sps.ttest_rel([per[x][b] for b in bugs],
                                             [per[y][b] for b in bugs]).pvalue)
                    if d5.size > 1 and not np.allclose(d5, d5[0]):
                        r = sps.bootstrap((d5,), np.mean, n_resamples=10000,
                                          method="BCa", random_state=0).confidence_interval
                        ci = f"[{r.low:+.3f},{r.high:+.3f}]"
                    else:
                        ci = "n/a"
                    print(f"{x + ' vs ' + y:34}{d5.mean():>+9.3f}{w:>10.3f}{tt:>9.3f}"
                          f"{ci:>20}{nz.size:>6}")
            print(f"  n = {len(bugs)} host bugs. 'disc' = bugs where the two arms")
            print("  differ at all; the Wilcoxon is computed over those.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="Lang")
    ap.add_argument("--mutated", action="store_true",
                    help="score the per-mutant arms against both targets")
    ap.add_argument("--features-csv", default="")
    ap.add_argument("--arms", default="")
    ap.add_argument("--raw", action="store_true",
                    help="print hit COUNTS instead of percentages")
    ap.add_argument("--targets", default="bug,mutation",
                    help="--mutated only: which ground truths to report")
    a = ap.parse_args()

    a.features_csv = a.features_csv or (
        f"data/output/analysis_sft/features_{a.project}_mut_run20.csv" if a.mutated
        else f"data/output/analysis_sft/features_{a.project}_run20.csv")
    # NB: the mutated control arm lands in fl_mut/none (out-dir is keyed on the
    # --mode value), whereas the unmutated one was written to fl/no_features.
    a.arms = a.arms or ("data/fl_mut/features:features,"
                        "data/fl_mut/annotated:annotated src,"
                        "data/fl_mut/none:no evidence" if a.mutated else
                        "data/fl/features:features,"
                        "data/fl/annotated:annotated src,"
                        "data/fl/no_features:no evidence")

    gt = faulty_methods(a.project)
    mut_gt = {}
    if a.mutated:
        from mutant_labels import mutated_methods
        mut_gt = mutated_methods(a.project)

    targets = [t.strip() for t in a.targets.split(",")] if a.mutated else ["bug"]
    any_rows = False
    for target in targets:
        arms = {}
        for spec in a.arms.split(","):
            d, tag = spec.rsplit(":", 1)
            rows = load_arm(d, gt, mut_gt, target)
            if rows:
                arms[tag] = rows
        if not arms:
            continue
        any_rows = True
        ceil = candidate_ceiling(a.features_csv, gt, a.mutated, target)
        if a.mutated:
            keys = {r["bug"] for rows in arms.values() for r in rows}
            own = sum(1 for r in list(arms.values())[0] if r["trace_source"] == "mutant")
            both = sum(1 for k in keys
                       if (mut_gt.get(k, {}).get("keys") or set()) & gt.get(
                           k.split("_", 1)[0].partition("-")[2], {}).get("keys", set()))
            note = (f"{own}/{len(list(arms.values())[0])} runs used the mutant's own "
                    f"failure trace; mutation and bug targets coincide for "
                    f"{both}/{len(keys)} instances")
            title = (f"{a.project} mutants — "
                     + ("MUTATION TARGET (the method PIT mutated)"
                        if target == "mutation" else
                        "BUG TARGET (the Defects4J faulty method)"))
        else:
            note, title = "", f"{a.project} Stage-2 fault localization"
        report(arms, ceil, title, note, cluster=a.mutated, raw=a.raw)

    if not any_rows:
        print("no FL runs found", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

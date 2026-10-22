"""
rq_mutation_analysis.py — empirical answers to the three mutation/coverage RQs.

RQ1  structural diversity -> coverage divergence of variants vs the unmutated original
RQ2  coverage divergence  -> reliability of the LLM's coverage-based reasoning
RQ3  mutation variations  -> test-suite blind spots (mutations the test cannot observe)

Operational definitions (stated so the claims are auditable):
  base version v            : a buggy program (Lang-v); its unmutated coverage is the
                              behavioral reference for the triggering test.
  variant / mutant          : a single-line mutation of v, same test, GT coverage.
  behaviorally equivalent    : a mutant whose mutated line is NOT executed by the test
   w.r.t. the test            (the test cannot observe it) -> a survived mutant / blind spot.
  coverage divergence        : 1 - Jaccard of the (line | branch) coverage sets between a
                              mutant and its unmutated original, over shared methods.
"""

from __future__ import annotations

import json
import re
import statistics as st
from collections import defaultdict

from callgraph_tools import load_callgraph

MODEL = "mistralai-Ministral-3-14B-Instruct-2512"
JSON = f"data/output/Lang_Method_Coverage_{MODEL}.json"


def lines_of(cov, methods):
    out = set()
    for m in methods:
        for e in cov.get(m, []):
            if isinstance(e, str):
                p = e.split("|", 1)[0].strip()
                if p.lstrip("-").isdigit():
                    out.add(int(p))
    return out


def branches_of(cov, methods):
    out = set()
    for m in methods:
        for e in cov.get(m, []):
            if not isinstance(e, str):
                continue
            parts = e.split("|")
            ln = parts[0].strip()
            if len(parts) >= 4:
                for cid in re.findall(r"(\d+)\s*:\s*\d+\s*/\s*\d+", parts[3]):
                    out.add((ln, cid))
    return out


def one_sided_conditions(cov, methods):
    """(#conditions covered on exactly one of two branches, #conditions total)."""
    one = total = 0
    for m in methods:
        for e in cov.get(m, []):
            if not isinstance(e, str):
                continue
            parts = e.split("|")
            if len(parts) >= 4:
                for cov_, tot_ in re.findall(r"\d+\s*:\s*(\d+)\s*/\s*(\d+)", parts[3]):
                    total += 1
                    if int(tot_) == 2 and int(cov_) == 1:
                        one += 1
    return one, total


def jaccard_div(a, b):
    if not a and not b:
        return 0.0
    return 1 - len(a & b) / len(a | b)


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs) ** 0.5
    vy = sum((y - my) ** 2 for y in ys) ** 0.5
    return cov / (vx * vy) if vx and vy else float("nan")


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    return pearson(ranks(xs), ranks(ys))


def main():
    cg = load_callgraph("data/raw/Lang-all_methods.json")
    mid2lines = defaultdict(set)
    for sig, muts in cg["mutations"].items():
        for mid_norm, info in muts.items():
            mid2lines[mid_norm].add(info["line"])

    data = json.load(open(JSON))
    mutants = [e for e in data if "method_coverage" in e]

    def base_of(mid):
        m = re.match(r"^(Lang-\d+)", mid)
        return m.group(1) if m else ""

    def avg_recall(entry, suffix):
        vals = [v for k, v in entry.items()
                if k.endswith(f"_{suffix}") and isinstance(v, (int, float))]
        return sum(vals) / len(vals) if vals else float("nan")

    # Per-mutant record. regime: 'exec' / 'equiv' (mutated line not executed) / 'unk'
    recs = []
    onesided_one = onesided_tot = 0
    for e in mutants:
        mid = e["mutant_id"]
        gt = e["method_coverage"]
        mlines = mid2lines.get(mid.replace("|", "_"), set())
        exec_lines = lines_of(gt, gt.keys())
        if not mlines:
            regime = "unk"
        elif mlines & exec_lines:
            regime = "exec"
        else:
            regime = "equiv"           # behaviorally equivalent w.r.t. the test
        o, t = one_sided_conditions(gt, gt.keys())     # branches from the MUTANT (has them)
        onesided_one += o
        onesided_tot += t
        recs.append({
            "base": base_of(mid), "regime": regime,
            "L": exec_lines, "recall": avg_recall(e, "line_recall"),
        })

    by_base = defaultdict(list)
    for r in recs:
        by_base[r["base"]].append(r)

    # RQ1: within-base pairwise line-coverage divergence, by regime pair.
    pair_equiv, pair_exec, pair_mixed = [], [], []
    per_mutant_div = {}                # id(rec) -> mean divergence to same-base peers
    for base, group in by_base.items():
        for i in range(len(group)):
            divs_i = []
            for j in range(len(group)):
                if i == j:
                    continue
                d = jaccard_div(group[i]["L"], group[j]["L"])
                divs_i.append(d)
                if j > i:
                    ri, rj = group[i]["regime"], group[j]["regime"]
                    if ri == rj == "equiv":
                        pair_equiv.append(d)
                    elif ri == rj == "exec":
                        pair_exec.append(d)
                    elif "exec" in (ri, rj) and "equiv" in (ri, rj):
                        pair_mixed.append(d)
            if divs_i:
                per_mutant_div[id(group[i])] = st.mean(divs_i)

    def pct(a, b):
        return 100 * a / b if b else float("nan")

    n_exec = sum(1 for r in recs if r["regime"] == "exec")
    n_equiv = sum(1 for r in recs if r["regime"] == "equiv")
    n_unk = sum(1 for r in recs if r["regime"] == "unk")
    known = n_exec + n_equiv
    print(f"=== MODEL: {MODEL} | {len(mutants)} mutants, {len(by_base)} base programs ===\n")

    print("RQ3 — mutation-revealed test blind spots")
    print(f"  mutated line EXECUTED by failing test : {n_exec} ({pct(n_exec,known):.1f}%)")
    print(f"  mutated line NOT executed (blind spot): {n_equiv} ({pct(n_equiv,known):.1f}%)")
    print(f"  (mutated line unknown in callgraph)   : {n_unk}")
    print(f"  one-sided covered conditions          : {onesided_one}/{onesided_tot} "
          f"({pct(onesided_one,onesided_tot):.1f}%) — latent branch blind spots")

    print("\nRQ1 — structural diversity -> coverage divergence (within-base, same test)")
    print(f"  pairwise line divergence, BOTH behaviorally equiv : "
          f"mean {st.mean(pair_equiv):.3f} median {st.median(pair_equiv):.3f} (n={len(pair_equiv)})")
    print(f"  pairwise line divergence, BOTH mutation-executed  : "
          f"mean {st.mean(pair_exec):.3f} median {st.median(pair_exec):.3f} (n={len(pair_exec)})")
    print(f"  pairwise line divergence, mixed                   : "
          f"mean {st.mean(pair_mixed):.3f} (n={len(pair_mixed)})")
    frac_zero_equiv = pct(sum(1 for d in pair_equiv if d == 0), len(pair_equiv))
    print(f"  equivalent pairs with IDENTICAL coverage          : {frac_zero_equiv:.1f}%")

    print("\nRQ2 — does coverage divergence degrade LLM coverage reasoning?")
    rec_exec = [r["recall"] for r in recs if r["regime"] == "exec" and r["recall"] == r["recall"]]
    rec_equiv = [r["recall"] for r in recs if r["regime"] == "equiv" and r["recall"] == r["recall"]]
    print(f"  LLM line_recall | mutation EXECUTED   : {st.mean(rec_exec):.3f} (n={len(rec_exec)})")
    print(f"  LLM line_recall | behaviorally equiv  : {st.mean(rec_equiv):.3f} (n={len(rec_equiv)})")
    xs = [per_mutant_div[id(r)] for r in recs if id(r) in per_mutant_div and r["recall"] == r["recall"]]
    ys = [r["recall"] for r in recs if id(r) in per_mutant_div and r["recall"] == r["recall"]]
    print(f"  corr(per-mutant divergence, line_recall): Pearson {pearson(xs,ys):.3f} "
          f"Spearman {spearman(xs,ys):.3f} (n={len(xs)})")
    within = [st.pstdev([r["recall"] for r in g if r["recall"] == r["recall"]])
              for g in by_base.values()
              if len([r for r in g if r["recall"] == r["recall"]]) >= 5]
    print(f"  within-base std of line_recall (>=5 mut): mean {st.mean(within):.3f} over {len(within)} bases")


if __name__ == "__main__":
    main()

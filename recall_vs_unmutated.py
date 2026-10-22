"""
recall_vs_unmutated.py — for each (project, model, BASE VERSION) and each metric,
the % of that base's mutants whose recall / hit-accuracy INCREASED vs DECREASED
vs stayed EQUAL relative to the UNMUTATED (original) version of that base.

Unit is the base program: e.g. Math-10 has N mutants; we report what % of those
N had method/line/branch recall (+ hit accuracy) higher / lower / equal than the
model's recall on the unmutated Math-10.

Baseline = the model's recall on the unmutated version `<Base>b`. Each mutant
`<Base>_<points>` is compared to its base's unmutated value. Metrics use the
EXPANDED columns (exp_*) from analyze_failures' recall_compare.csv (exp == raw
for method/branch; exp is the meaningful one for line/hit). A mutant is counted
for a metric only when BOTH its value and the baseline are finite (non-NaN);
e.g. branch is skipped when the method has no branches.

Reads:  data/output/analysis/<stem>/recall_compare.csv   (all-runs analysis)
Writes: data/output/analysis/recall_vs_unmutated.csv
        rows: project, model, base_version, metric, n, up, down, eq,
              pct_up, pct_down, pct_eq, mean_delta   (delta = mutated - unmutated)

  python recall_vs_unmutated.py
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

from analyze_failures import PROJECTS, MODELS, entry_version

ANALYSIS = Path("data/output/analysis_completed")
METRICS = ["method_recall", "line_recall", "branch_recall", "hit_accuracy"]
OUT = ANALYSIS / "recall_vs_unmutated.csv"


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def process(csv_path: Path):
    """Return {base_version: {metric: [up, down, eq, sum_delta]}} for one model."""
    rows = list(csv.DictReader(open(csv_path)))
    # unmutated baseline per base version
    base = defaultdict(dict)              # version -> {metric: value}
    for r in rows:
        if r["source"] != "unmutated":
            continue
        v = entry_version(r["mutant_id"])
        for met in METRICS:
            val = _f(r.get(f"exp_{met}"))
            if val is not None:
                base[v][met] = val

    stat = defaultdict(lambda: {met: [0, 0, 0, 0.0] for met in METRICS})
    for r in rows:
        if r["source"] != "mutated":
            continue
        v = entry_version(r["mutant_id"])
        bvals = base.get(v)
        if not bvals:
            continue
        for met in METRICS:
            mv = _f(r.get(f"exp_{met}"))
            bv = bvals.get(met)
            if mv is None or bv is None:
                continue
            s = stat[v][met]
            d = mv - bv
            if d > 1e-9:
                s[0] += 1
            elif d < -1e-9:
                s[1] += 1
            else:
                s[2] += 1
            s[3] += d
    return stat


def main() -> None:
    out_rows = []
    for project in PROJECTS:
        for slug in MODELS:
            stem = f"{project}_Method_Coverage_{slug}"
            cp = ANALYSIS / stem / "recall_compare.csv"
            if not cp.exists():
                continue
            stat = process(cp)
            for version in sorted(stat):
                for met in METRICS:
                    up, down, eq, sumd = stat[version][met]
                    n = up + down + eq
                    if n == 0:
                        continue
                    out_rows.append({
                        "project": project, "model": slug,
                        "base_version": version, "metric": met,
                        "n": n, "up": up, "down": down, "eq": eq,
                        "pct_up": round(100 * up / n, 1),
                        "pct_down": round(100 * down / n, 1),
                        "pct_eq": round(100 * eq / n, 1),
                        "mean_delta": round(sumd / n, 4),
                    })

    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"✓ wrote {OUT}  ({len(out_rows)} rows)")

    # ---- per (project, model, metric) rollup over base versions -------------
    # macro = mean of the per-base percentages (each base weighted equally).
    # pooled = over ALL the project's mutants (weighted by mutant count).
    groups = defaultdict(list)
    for r in out_rows:
        groups[(r["project"], r["model"], r["metric"])].append(r)
    roll = []
    for (project, model, met), rs in groups.items():
        nb = len(rs)
        U = sum(r["up"] for r in rs)
        D = sum(r["down"] for r in rs)
        E = sum(r["eq"] for r in rs)
        T = U + D + E
        roll.append({
            "project": project, "model": model, "metric": met,
            "n_bases": nb, "n_mutants": T,
            # macro: average of the per-base percentages
            "avg_pct_up": round(sum(r["pct_up"] for r in rs) / nb, 1),
            "avg_pct_down": round(sum(r["pct_down"] for r in rs) / nb, 1),
            "avg_pct_eq": round(sum(r["pct_eq"] for r in rs) / nb, 1),
            "avg_mean_delta": round(sum(r["mean_delta"] for r in rs) / nb, 4),
            # pooled: over all mutants in the project
            "pooled_pct_up": round(100 * U / T, 1) if T else 0.0,
            "pooled_pct_down": round(100 * D / T, 1) if T else 0.0,
            "pooled_pct_eq": round(100 * E / T, 1) if T else 0.0,
        })
    roll.sort(key=lambda r: (r["project"], r["model"], r["metric"]))
    out2 = ANALYSIS / "recall_vs_unmutated_by_model.csv"
    with open(out2, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(roll[0].keys()))
        w.writeheader()
        w.writerows(roll)
    print(f"✓ wrote {out2}  ({len(roll)} rows)")


if __name__ == "__main__":
    main()

"""
blind_spot_per_mutant.py — per-MUTANT (bundle) reframing of the blind-spot
analysis, dropping the operator breakdown.

Unit = the mutant (a bundle of ~3 mutations applied together), not the line and
not the operator. A mutant's candidate lines are its mutated lines that are
covered in the unmutated ground truth. Each line gets the usual category
(no_branch / branch_identical = blind; branch_differ / vanished = observable);
the mutant is reduced to ONE category by "most-observable line wins"
(vanished > branch_differ > branch_identical > no_branch), so:

  a mutant is line-observable   iff some line vanished
  a mutant is branch-observable iff some line vanished OR branch-differs
  a mutant is blind             iff every line is present with identical branch

Rows: (project, model). model = 'ground_truth' (mutant GT vs unmutated GT, the
coverage-criterion ceiling) and one row per LLM (unmutated GT baseline vs the
LLM-reconstructed mutant coverage = majority over runs, expanded; same semantics
as blind_spot_merged_llm). On LLM rows 'vanished' means the model did not predict
the line.

Output: data/output/analysis/blind_spots/blind_spot_per_mutant.csv
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict

from blind_spot import (
    build_gt, index_cov, majority_llm_index, model_files, pretty, OUT,
)
from callgraph_tools import _bug_version_from_mutation_id
from expand_coverage import expand_run

PRIORITY = {"vanished": 3, "branch_differ": 2, "branch_identical": 1, "no_branch": 0}
PROJECTS = ("Lang", "Math", "Chart", "Cli", "Csv")


def single_mutation_mids(proj: str) -> set:
    """mutant_ids whose mutant bundles EXACTLY ONE mutation — so the coverage
    delta is attributable to that single change (no sibling-mutation confound)."""
    from pathlib import Path
    p = Path(f"data/raw/{proj}_mutation_info.json")
    if not p.exists():
        return set()
    mi = json.load(open(p))
    out = set()
    for el in mi:
        for m in el.get("mutants", []):
            if len(m.get("mutations", [])) == 1:
                out.add(m["mutant_id"])
    return out


def _agg_row(proj: str, model: str, by_mutant: dict) -> dict:
    counts = {"no_branch": 0, "branch_identical": 0, "branch_differ": 0, "vanished": 0}
    for cats in by_mutant.values():
        counts[max(cats, key=lambda c: PRIORITY[c])] += 1   # most-observable wins
    n = sum(counts.values()) or 1
    line_blind = 100 * (n - counts["vanished"]) / n
    branch_blind = 100 * (counts["no_branch"] + counts["branch_identical"]) / n
    return {
        "project": proj, "n_candidates": sum(counts.values()), "model": model,
        "no_branch": counts["no_branch"],
        "branch_identical": counts["branch_identical"],
        "branch_differ": counts["branch_differ"],
        "vanished": counts["vanished"],
        "line_blind_pct": round(line_blind, 1),
        "branch_blind_pct": round(branch_blind, 1),
        "branch_catch_pct": round(line_blind - branch_blind, 1),
    }


def _llm_category(ub, ml, key):
    """Variant-A line category: unmutated GT branch `ub` vs LLM mutant map `ml`."""
    if key not in ml:
        return "vanished"                  # LLM did not predict the line
    if ub is None and ml[key] is None:
        return "no_branch"
    if ub == ml[key]:
        return "branch_identical"
    return "branch_differ"


def per_mutant_rows(proj: str) -> list:
    gt, unmut_gt = build_gt(proj)          # gt: {(mid,f,L): (cat, is_blind)}
    # All mutants (bundles). The sibling-mutation attribution confound is
    # acknowledged as a threat to validity rather than filtered here.
    rows = []

    # Ground-truth oracle row.
    by_mut_gt = defaultdict(list)
    for (mid, f, L), (cat, _b) in gt.items():
        by_mut_gt[mid].append(cat)
    rows.append(_agg_row(proj, "ground_truth", by_mut_gt))

    # One row per model (LLM-reconstructed mutant coverage).
    for suffix, path in model_files(proj).items():
        d = json.load(open(path))
        run_re = re.compile(re.escape(suffix) + r"_run_(\d+)_method_coverage$")
        mut_llm = {}
        for e in d:
            mid = str(e.get("mutant_id", ""))
            if mid.endswith("b"):
                continue
            runs = [k for k in e if run_re.match(k)]
            if runs:
                mut_llm[mid] = majority_llm_index([
                    index_cov(expand_run(e[k], e.get("method_coverage", {}), marker_fn=None))
                    for k in runs])
        by_mut_llm = defaultdict(list)
        for (mid, f, L) in gt:
            ver = _bug_version_from_mutation_id(mid)
            ub = unmut_gt.get(ver, {}).get((f, L))
            by_mut_llm[mid].append(_llm_category(ub, mut_llm.get(mid, {}), (f, L)))
        rows.append(_agg_row(proj, pretty(suffix), by_mut_llm))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for proj in PROJECTS:
        from pathlib import Path
        if not model_files(proj) or not Path(f"data/raw/{proj}_mutation_info.json").exists():
            continue
        rows += per_mutant_rows(proj)
        print(f"[{proj}] mutants with >=1 candidate line: {rows[-1]['n_candidates']}")
    cols = ["project", "n_candidates", "model", "no_branch", "branch_identical",
            "branch_differ", "vanished", "line_blind_pct", "branch_blind_pct",
            "branch_catch_pct"]
    out = OUT / "blind_spot_per_mutant.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()

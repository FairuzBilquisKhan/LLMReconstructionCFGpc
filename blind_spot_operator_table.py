"""
blind_spot_operator_table.py — per-(project, operator) table over mutants
(single-mutation in the default table; all 1-4-mutation mutants in the *_multi
table), evaluating each model's BEST run on the mutated version. STD excluded.

LLM coverage is read from the ORIGINAL source json (raw, marker-level run
coverage — NOT expanded), used as-is. Best run = the run index with the highest
micro recall (method / line / branch) vs the mutant GT, chosen once per
(project, model); a separate table is emitted per criterion. Counts are POOLED
(summed) across the six models.

Columns:
  candidates        # mutated lines (one per model's best run) executed in the
                    MUTANT ground truth (gt_covered=1), STD excluded.
  llm_cover         # of those the LLM run predicts (expanded) — the reach data.
  llm_cover_pct     100 * llm_cover / candidates.
  branch_yes        # branch ids (conditions) on candidate lines the LLM REACHED.
  branch_diff       # of those (reached-line) branch ids whose coverage changed
                    unmut -> mut GT.
  LLM_branch_diff   % of those changed branch ids the LLM reproduces (its
                    per-condition coverage matches the MUTANT GT).
  All branch columns are restricted to lines the LLM reached (predicted).
  line_diff_GT      Σ |unmut GT Δ mut GT| over ALL covered (file,line) pairs —
                    total coverage lines that vanished/appeared due to the
                    mutation (not restricted to the mutated method).
  line_diff_LLM     Σ |LLM(mut) Δ mut GT| over ALL covered (file,line) pairs —
                    total line-coverage disagreement of the LLM on the mutant.

Output: data/output/analysis/blind_spots/blind_spot_operator_table.csv
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from blind_spot import index_cov, model_files, pretty, OUT
from callgraph_tools import _bug_version_from_mutation_id
from expand_coverage import expand_run

PROJECTS = ("Lang", "Math", "Chart", "Cli", "Csv")

# The six base models only — exclude -fullbody / mini-swe and other variants that
# also match the coverage-file glob.
CANONICAL = {
    "gpt-4o-mini", "google-gemma-3-12b-it", "Qwen-Qwen2.5-Coder-14B-Instruct",
    "RedHatAI-DeepSeek-Coder-V2-Lite-Instruct-FP8", "mistralai-Codestral-22B-v0.1",
    "mistralai-Ministral-3-14B-Instruct-2512",
}


def canon_files(proj: str) -> dict:
    return {k: v for k, v in model_files(proj).items() if k in CANONICAL}


def canon_expanded_files(proj: str) -> dict:
    """{model_suffix -> path of the ORIGINAL source coverage json} for the six
    canonical models. The run coverage here is RAW (marker-level, NOT expanded)
    and is used as-is. GT keys (method_coverage, *_unmutated_*) are the per-line
    ground truth."""
    out = {}
    for suffix in CANONICAL:
        p = Path(f"data/output/{proj}_Method_Coverage_{suffix}.json")
        if p.exists():
            out[suffix] = str(p)
    return out


def _cond_dict(br):
    """{cond_id: (covered, total)} from index_cov's branch tuple; {} if no branch."""
    return {c: (cov, tot) for c, cov, tot in br} if br else {}


CRITERIA = ("method", "line", "branch")   # how the best run is chosen


def _branchset(idx):
    """{(file, line, cond_id)} branch ids from an index_cov map."""
    return {(f, l, c) for (f, l), br in idx.items() if br for (c, _x, _y) in br}


def _bare_names(cov):
    """Set of bare method names in a method_coverage dict (init/clinit excluded)."""
    out = set()
    for sig in cov or {}:
        base = sig.split("(", 1)[0].replace(":", ".")
        parts = [p for p in base.split(".") if p]
        n = parts[-1] if parts else base
        if n not in ("<init>", "<clinit>"):
            out.add(n)
    return out


def _count_ops(muts, mut_idx, unmut_idx, runs_by_mid):
    """Per-operator counters for one chosen run per mutant (runs_by_mid: mid -> [index_cov])."""
    agg = defaultdict(lambda: defaultdict(float))
    for mid, op, f, L in muts:
        if mid not in mut_idx:
            continue
        midx = mut_idx[mid]
        if (f, L) not in midx:                  # mutated line not covered in mut GT
            continue
        uidx = unmut_idx.get(_bug_version_from_mutation_id(mid), {})
        in_unmut = (f, L) in uidx
        mut_d = _cond_dict(midx[(f, L)])
        unm_d = _cond_dict(uidx.get((f, L)))
        ld_gt = len(set(uidx) ^ set(midx))
        mut_keys = set(midx)
        for lidx in runs_by_mid.get(mid, []):
            a = agg[op]
            a["candidates"] += 1
            reached = (f, L) in lidx            # LLM predicted the mutated line
            if reached:
                a["llm_cover"] += 1
            # Branch data is counted ONLY on lines the LLM reached — otherwise the
            # model never had branch info there and the branch would be an
            # automatic miss, unfairly inflating branch_diff.
            if mut_d and reached:
                a["branch_yes"] += len(mut_d)
                if in_unmut:
                    llm_d = _cond_dict(lidx.get((f, L)))
                    for c, mv in mut_d.items():
                        if unm_d.get(c) != mv:
                            a["branch_diff"] += 1
                            if llm_d.get(c) == mv:
                                a["llm_branch_match"] += 1
            a["line_diff_GT"] += ld_gt
            a["line_diff_LLM"] += len(set(lidx) ^ mut_keys)
    return agg


def _row(proj, op, model, a):
    c, bd = a["candidates"], a["branch_diff"]
    return {
        "project": proj, "operator": op, "model": model,
        "candidates": int(c), "llm_cover": int(a["llm_cover"]),
        "llm_cover_pct": round(100 * a["llm_cover"] / c, 1) if c else "",
        "branch_yes": int(a["branch_yes"]), "branch_diff": int(bd),
        "llm_branch_match": int(a["llm_branch_match"]),
        "LLM_branch_diff": round(100 * a["llm_branch_match"] / bd, 1) if bd else "",
        "line_diff_GT": int(a["line_diff_GT"]), "line_diff_LLM": int(a["line_diff_LLM"]),
    }


def mutations(proj: str, single_only: bool) -> list:
    """List of (mutant_id, operator, file, line) for non-STD mutations.

    single_only=True  -> only mutants with exactly one mutation (clean per-op
                         attribution). single_only=False -> all mutants (1-4
                         mutations); each mutation attributed to its own operator
                         (sibling-mutation confound = a threat to validity)."""
    mi = json.load(open(f"data/raw/{proj}_mutation_info.json"))
    out = []
    for el in mi:
        for m in el.get("mutants", []):
            muts = m.get("mutations", [])
            if single_only and len(muts) != 1:
                continue
            for mut in muts:
                if mut.get("mutator") == "STD" or not str(mut.get("line", "")).isdigit():
                    continue
                out.append((m["mutant_id"], mut["mutator"], mut.get("target_file", ""),
                            int(mut["line"])))
    return out


def rows_for(proj: str, single_only: bool = True) -> dict:
    """Return {criterion: [per-model rows]} where the model's best run is chosen
    by method / line / branch micro-recall (vs mutant GT), one mapping each."""
    muts = mutations(proj, single_only)
    if not muts:
        return {c: [] for c in CRITERIA}
    files = canon_expanded_files(proj)        # ORIGINAL raw (un-expanded) coverage

    # Ground truth per mutant: index (file,line)->branch, bare method names.
    any_d = json.load(open(next(iter(files.values()))))
    unmut_idx, mut_idx, gt_meth = {}, {}, {}
    for e in any_d:
        mid = str(e.get("mutant_id", ""))
        if mid.endswith("b"):
            unmut_idx[mid[:-1]] = index_cov(e.get(f"{mid}_unmutated_method_coverage", {}))
        else:
            mc = e.get("method_coverage", {})
            mut_idx[mid] = index_cov(mc)
            gt_meth[mid] = _bare_names(mc)

    out = {c: [] for c in CRITERIA}
    for suffix, path in files.items():
        model = pretty(suffix)
        d = json.load(open(path))
        run_re = re.compile(re.escape(suffix) + r"_run_(\d+)_method_coverage$")

        # Per mutant: each run's index map and its bare method names.
        run_cov, run_meth = {}, {}
        for e in d:
            mid = str(e.get("mutant_id", ""))
            if mid.endswith("b"):
                continue
            rc = {run_re.match(k).group(1): index_cov(e[k]) for k in e if run_re.match(k)}
            rm = {run_re.match(k).group(1): _bare_names(e[k]) for k in e if run_re.match(k)}
            if rc:
                run_cov[mid], run_meth[mid] = rc, rm

        # Micro recall per run index, for each criterion.
        acc = {c: [defaultdict(int), defaultdict(int)] for c in CRITERIA}  # [inter, tot]
        for mid, rc in run_cov.items():
            g = mut_idx.get(mid, {})
            gl, gb, gm = set(g), _branchset(g), gt_meth.get(mid, set())
            for idx, ric in rc.items():
                acc["line"][0][idx] += len(set(ric) & gl);          acc["line"][1][idx] += len(gl)
                rb = _branchset(ric)
                acc["branch"][0][idx] += len(rb & gb);              acc["branch"][1][idx] += len(gb)
                acc["method"][0][idx] += len(run_meth[mid][idx] & gm); acc["method"][1][idx] += len(gm)

        best = {}
        for c in CRITERIA:
            inter, tot = acc[c]
            best[c] = (max(inter, key=lambda i: inter[i] / tot[i] if tot[i] else 0.0)
                       if inter else None)
        print(f"   [{proj}/{model}] best run by  "
              + "  ".join(f"{c}=run_{best[c]}" for c in CRITERIA))

        for c in CRITERIA:
            bc = best[c]
            runs_by_mid = {mid: [rc[bc]] for mid, rc in run_cov.items() if bc in rc}
            agg = _count_ops(muts, mut_idx, unmut_idx, runs_by_mid)
            for op, a in sorted(agg.items()):
                out[c].append(_row(proj, op, model, a))
    return out


def aggregate_over_models(rows: list) -> list:
    """One row per (project, operator): all counts SUMMED (pooled) across models;
    the two percentages recomputed from the summed counts."""
    by = defaultdict(list)
    for r in rows:
        by[(r["project"], r["operator"])].append(r)
    out = []
    for (proj, op), rs in sorted(by.items()):
        s = lambda k: sum(r[k] for r in rs)
        cand, cover = s("candidates"), s("llm_cover")
        bdiff, bmatch = s("branch_diff"), s("llm_branch_match")
        out.append({
            "project": proj, "operator": op,
            "candidates": cand,
            "llm_cover": cover,                       # raw count (of candidates)
            "LLM_cover_pct": round(100 * cover / cand, 1) if cand else "",
            "branch_yes": s("branch_yes"),
            "branch_diff": bdiff,
            "LLM_branch_captured": bmatch,            # raw count (of branch_diff)
            "LLM_branch_pct": round(100 * bmatch / bdiff, 1) if bdiff else "",
            "line_diff_GT": s("line_diff_GT"),
            "line_diff_LLM": s("line_diff_LLM"),
        })
    return out


def run_mode(single_only: bool, suffix: str) -> None:
    label = "single-mutation" if single_only else "all mutants (1-4)"
    per_crit = {c: [] for c in CRITERIA}
    for proj in PROJECTS:
        if not canon_expanded_files(proj) or not Path(f"data/raw/{proj}_mutation_info.json").exists():
            continue
        res = rows_for(proj, single_only)
        for c in CRITERIA:
            per_crit[c] += res[c]

    cols = ["project", "operator", "candidates", "llm_cover", "LLM_cover_pct",
            "branch_yes", "branch_diff", "LLM_branch_captured", "LLM_branch_pct",
            "line_diff_GT", "line_diff_LLM"]
    for c in CRITERIA:
        agg = aggregate_over_models(per_crit[c])
        out = OUT / f"blind_spot_operator_table{suffix}_best{c}.csv"
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(agg)
        print(f"wrote {out.name} ({len(agg)} rows, {label}, best-by-{c}recall)")
    print()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    run_mode(True, "")          # single-mutation -> blind_spot_operator_table_best{method,line,branch}.csv
    run_mode(False, "_multi")   # all mutants 1-4 -> blind_spot_operator_table_multi_best*.csv


if __name__ == "__main__":
    main()

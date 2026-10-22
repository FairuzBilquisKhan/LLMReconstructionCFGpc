"""
blind_spot.py — Story-B blind-spot analysis (mutant vs unmutated coverage).

A "latent blind spot" is a mutation whose line is COVERED in the unmutated GT
(the suite executes it) yet whose coverage is UNCHANGED by the structural
variation — so a coverage criterion is blind to it. At the mutated line we
compare the mutant vs unmutated coverage entry:

  (a) no-branch, present in both      -> BLIND  (value op, no branch to flip)
  (b) branch present, identical       -> BLIND  (branch outcome unchanged)
  (c) branch coverage differs         -> observable (branch criterion catches it)
  (d) line's coverage vanishes         -> observable (control-flow change)

Line coverage sees only (d); branch coverage additionally sees (c). STD
(statement deletion) is a deletion artifact (the line vanishes by construction)
and is flagged, not counted in the headline.

Outputs (data/output/analysis/blind_spots/):
  blind_spot_merged.csv  GT-based T1+T2 per (project, operator)
  blind_spot_T3.csv      per (project, operator, model): can the LLM-reconstructed
                         coverage reproduce the GT blind/observable label without
                         executing the mutant?
"""

from __future__ import annotations

import csv
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from callgraph_tools import _bug_version_from_mutation_id
from analyze_failures import fqn_to_path
from expand_coverage import expand_run

ABSENT = "__absent__"          # sentinel: line not present in a coverage map
OUT = Path("data/output/analysis/blind_spots")


def index_cov(cov: dict) -> dict:
    """{(file, line) -> branch-detail} for a method_coverage dict.
    branch-detail is None (present, no branch) or a sorted tuple of
    (cond_id, covered, total). Absent keys mean the line is not covered."""
    out = {}
    for sig, ents in (cov or {}).items():
        if not isinstance(ents, list):
            continue
        f = fqn_to_path(sig)
        for e in ents:
            if not isinstance(e, str):
                continue
            p = e.split("|")
            if not p[0].strip().isdigit():
                continue
            L = int(p[0])
            br = None
            if len(p) >= 4:
                br = tuple(sorted(
                    (int(c), int(x), int(y))
                    for c, x, y in re.findall(r"(\d+)\s*:\s*(\d+)\s*/\s*(\d+)", p[3])
                )) or None
            out[(f, L)] = br
    return out


def gt_category(unmut_idx, mut_idx, key):
    """Classify a candidate line (covered in unmutated) into a/b/c/d + blind flag.
    Returns (category, is_blind) or None if not a candidate (not covered unmutated)."""
    if key not in unmut_idx:
        return None
    ub = unmut_idx[key]
    if key not in mut_idx:
        return ("vanished", False)
    mb = mut_idx[key]
    if ub is None and mb is None:
        return ("no_branch", True)
    if ub == mb:
        return ("branch_identical", True)
    return ("branch_differ", False)


def load_mutations(proj):
    """[(mutant_id, operator, target_file, line_int)] from the mutation-info JSON."""
    mi = json.load(open(f"data/raw/{proj}_mutation_info.json"))
    out = []
    for el in mi:
        for m in el.get("mutants", []):
            mid = m["mutant_id"]
            for mut in m.get("mutations", []):
                if str(mut.get("line", "")).isdigit():
                    out.append((mid, mut["mutator"], mut.get("target_file", ""),
                                int(mut["line"])))
    return out


def model_files(proj):
    """{model_suffix -> path} for a project (skip locks/expanded)."""
    out = {}
    for f in sorted(glob.glob(f"data/output/{proj}_Method_Coverage_*.json")):
        if ".lock" in f or "expanded" in f:
            continue
        out[f.split("_Method_Coverage_")[1][:-len(".json")]] = f
    return out


def pretty(suffix):
    for p in ("mistralai-", "RedHatAI-", "neuralmagic-", "google-", "codellama-", "Qwen-"):
        if suffix.startswith(p):
            return suffix[len(p):]
    return suffix


def build_gt(proj):
    """From one model file (GT is identical across files): mutant GT index per
    mutant_id and unmutated GT index per version. Returns (gt_blind dict, cats).
    gt_blind: {(mutant_id, file, line) -> (category, is_blind)}."""
    any_file = next(iter(model_files(proj).values()))
    d = json.load(open(any_file))
    mut_gt, unmut_gt = {}, {}
    for e in d:
        mid = str(e.get("mutant_id", ""))
        if mid.endswith("b"):
            unmut_gt[mid[:-1]] = index_cov(e.get(f"{mid}_unmutated_method_coverage", {}))
        else:
            mut_gt[mid] = index_cov(e.get("method_coverage", {}))
    gt = {}
    for mid, op, f, L in load_mutations(proj):
        ver = _bug_version_from_mutation_id(mid)
        if ver not in unmut_gt or mid not in mut_gt:
            continue
        cat = gt_category(unmut_gt[ver], mut_gt[mid], (f, L))
        if cat is not None:
            gt[(mid, f, L)] = cat
    return gt, unmut_gt


# ---------------------------------------------------------------------------

def merged_rows(proj, gt):
    """T1+T2 per operator (GT only)."""
    agg = defaultdict(lambda: dict(n=0, no_branch=0, branch_identical=0,
                                   branch_differ=0, vanished=0))
    op_of = {(mid, f, L): op for mid, op, f, L in load_mutations(proj)}
    for key, (cat, _blind) in gt.items():
        op = op_of.get(key, "?")
        a = agg[op]
        a["n"] += 1
        a[cat] += 1
    rows = []
    for op in sorted(agg):
        a = agg[op]
        n = a["n"] or 1
        blind = a["no_branch"] + a["branch_identical"]
        line_blind = 100 * (a["n"] - a["vanished"]) / n
        branch_blind = 100 * blind / n
        rows.append({
            "project": proj, "operator": op, "artifact": "STD" if op == "STD" else "",
            "n_candidates": a["n"],
            "no_branch": a["no_branch"], "branch_identical": a["branch_identical"],
            "branch_differ": a["branch_differ"], "vanished": a["vanished"],
            "line_blind_pct": round(line_blind, 1),
            "branch_blind_pct": round(branch_blind, 1),
            "branch_catch_pct": round(line_blind - branch_blind, 1),
        })
    return rows


def majority_llm_index(run_indices):
    """Aggregate per-run {(file,line)->branch} maps into one by MAJORITY presence
    (covered in >= half the runs); branch detail = modal value among covering runs."""
    n = len(run_indices)
    seen = defaultdict(list)
    for idx in run_indices:
        for key, br in idx.items():
            seen[key].append(br)
    return {key: Counter(brs).most_common(1)[0][0]
            for key, brs in seen.items() if 2 * len(brs) >= n}


def merged_llm_rows(proj, gt, unmut_gt):
    """Same a/b/c/d breakdown as merged_rows, but comparing UNMUTATED GT (baseline)
    vs MUTANT LLM (majority of runs, expanded) at the mutated line — i.e. can the
    LLM's reconstructed mutant coverage capture the blind/observable distinction?

    NOTE the semantic shift from the GT table: here 'vanished' means the LLM does
    NOT predict the line (sparsity / it thinks the line is uncovered), not a
    control-flow removal. Per (project, model, operator)."""
    op_of = {(mid, f, L): op for mid, op, f, L in load_mutations(proj)}
    rows = []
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
        agg = defaultdict(lambda: dict(n=0, no_branch=0, branch_identical=0,
                                       branch_differ=0, vanished=0))
        for (mid, f, L) in gt:
            ver = _bug_version_from_mutation_id(mid)
            ub = unmut_gt.get(ver, {}).get((f, L))
            ml = mut_llm.get(mid, {})
            a = agg[op_of.get((mid, f, L), "?")]
            a["n"] += 1
            if (f, L) not in ml:
                a["vanished"] += 1
            elif ub is None and ml[(f, L)] is None:
                a["no_branch"] += 1
            elif ub == ml[(f, L)]:
                a["branch_identical"] += 1
            else:
                a["branch_differ"] += 1
        for op in sorted(agg):
            a = agg[op]
            n = a["n"] or 1
            blind = a["no_branch"] + a["branch_identical"]
            line_blind = 100 * (a["n"] - a["vanished"]) / n
            branch_blind = 100 * blind / n
            rows.append({
                "project": proj, "model": pretty(suffix), "operator": op,
                "artifact": "STD" if op == "STD" else "",
                "n_candidates": a["n"], "no_branch": a["no_branch"],
                "branch_identical": a["branch_identical"], "branch_differ": a["branch_differ"],
                "vanished": a["vanished"],
                "line_blind_pct": round(line_blind, 1),
                "branch_blind_pct": round(branch_blind, 1),
                "branch_catch_pct": round(line_blind - branch_blind, 1),
            })
    return rows


_CAT = {"no_branch": "a", "branch_identical": "b", "branch_differ": "c", "vanished": "d"}


def blind_spot_vs_llm_rows(proj, gt):
    """One row per (project, model, operator): the GT blind-spot breakdown
    (a/b/c/d from mutant-GT vs unmutated-GT — model-independent) plus the % of
    those candidate lines the MUTANT LLM covers (majority of runs, expanded).
    GT_blind_% = (a+b)/N, GT_caught_% = (c+d)/N."""
    op_of = {(mid, f, L): op for mid, op, f, L in load_mutations(proj)}
    gt_agg = defaultdict(lambda: dict(a=0, b=0, c=0, d=0))
    for key, (cat, _b) in gt.items():
        gt_agg[op_of.get(key, "?")][_CAT[cat]] += 1

    rows = []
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
        llm_cov = defaultdict(int)
        for (mid, f, L) in gt:
            if (f, L) in mut_llm.get(mid, {}):
                llm_cov[op_of.get((mid, f, L), "?")] += 1
        for op in sorted(gt_agg):
            g = gt_agg[op]
            N = g["a"] + g["b"] + g["c"] + g["d"]
            if not N:
                continue
            rows.append({
                "project": proj, "model": pretty(suffix), "operator": op,
                "artifact": "STD" if op == "STD" else "",
                "N": N, "a_no_branch": g["a"], "b_branch_identical": g["b"],
                "c_branch_differ": g["c"], "d_vanished": g["d"],
                "GT_blind_pct": round(100 * (g["a"] + g["b"]) / N, 1),
                "GT_caught_pct": round(100 * (g["c"] + g["d"]) / N, 1),
                "LLM_mut_covered_pct": round(100 * llm_cov[op] / N, 1),
            })
    return rows


def t3_rows(proj, gt):
    """Per (operator, model): does LLM-reconstructed coverage reproduce the GT
    blind/observable label? Uses the model's first run as the mutant prediction,
    EXPANDED (prediction-boundary, against the matching GT) so interior mutated
    lines of predicted blocks are counted, not just block-end markers."""
    op_of = {(mid, f, L): op for mid, op, f, L in load_mutations(proj)}
    rows = []
    for suffix, path in model_files(proj).items():
        d = json.load(open(path))
        mut_llm, unmut_llm = {}, {}
        run_re = re.compile(re.escape(suffix) + r"_run_(\d+)_method_coverage$")
        has_unmut_llm = False
        for e in d:
            mid = str(e.get("mutant_id", ""))
            if mid.endswith("b"):
                k = f"{mid}_unmutated_{suffix}_method_coverage"
                gk = f"{mid}_unmutated_method_coverage"
                if k in e:
                    has_unmut_llm = True
                    unmut_llm[mid[:-1]] = index_cov(
                        expand_run(e[k], e.get(gk, {}), marker_fn=None))
            else:
                runs = sorted((int(run_re.match(k).group(1)), k)
                              for k in e if run_re.match(k))
                if runs:
                    mut_llm[mid] = index_cov(                  # first run, expanded
                        expand_run(e[runs[0][1]], e.get("method_coverage", {}),
                                   marker_fn=None))
        if not has_unmut_llm:
            rows.append({"project": proj, "model": pretty(suffix), "operator": "ALL",
                         "note": "no unmutated LLM coverage", "n": 0})
            continue

        agg = defaultdict(lambda: dict(n=0, gt_blind=0, llm_blind=0, agree=0,
                                       tp=0, llm_cov_unmut=0, cov_n=0, cov_agree=0))
        for key, (_cat, gt_blind) in gt.items():
            mid, f, L = key
            ver = _bug_version_from_mutation_id(mid)
            lu = unmut_llm.get(ver, {})
            lm = mut_llm.get(mid, {})
            ue = lu.get((f, L), ABSENT)
            me = lm.get((f, L), ABSENT)
            llm_blind = (ue == me)
            covered = (f, L) in lu               # LLM actually predicts this line
            op = op_of.get(key, "?")
            for bucket in (op, "ALL"):
                if bucket == "ALL" and op == "STD":
                    continue
                a = agg[bucket]
                a["n"] += 1
                a["gt_blind"] += int(gt_blind)
                a["llm_blind"] += int(llm_blind)
                a["agree"] += int(llm_blind == gt_blind)
                a["tp"] += int(gt_blind and llm_blind)
                a["llm_cov_unmut"] += int(covered)
                if covered:                       # subset where the LLM has an opinion
                    a["cov_n"] += 1
                    a["cov_agree"] += int(llm_blind == gt_blind)
        for op in sorted(agg):
            a = agg[op]
            n = a["n"] or 1
            rows.append({
                "project": proj, "model": pretty(suffix), "operator": op,
                "n": a["n"],
                "gt_blind_pct": round(100 * a["gt_blind"] / n, 1),
                "llm_blind_pct": round(100 * a["llm_blind"] / n, 1),
                "agreement_pct": round(100 * a["agree"] / n, 1),
                "blind_recall_pct": round(100 * a["tp"] / a["gt_blind"], 1) if a["gt_blind"] else "",
                "blind_precision_pct": round(100 * a["tp"] / a["llm_blind"], 1) if a["llm_blind"] else "",
                "llm_covers_unmut_pct": round(100 * a["llm_cov_unmut"] / n, 1),
                "n_llm_covered": a["cov_n"],
                "agreement_on_covered_pct": round(100 * a["cov_agree"] / a["cov_n"], 1) if a["cov_n"] else "",
            })
    return rows


def write_csv(path, rows):
    if not rows:
        return
    cols = list({k: None for r in rows for k in r})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    merged, merged_llm, t3, gt_vs_llm = [], [], [], []
    for proj in ("Lang", "Math", "Cli", "Csv", "Chart"):
        if not model_files(proj) or not Path(f"data/raw/{proj}_mutation_info.json").exists():
            print(f"[{proj}] no coverage/mutation data; skipping")
            continue
        gt, unmut_gt = build_gt(proj)
        print(f"[{proj}] candidate lines (covered in unmutated GT): {len(gt)}")
        merged += merged_rows(proj, gt)
        merged_llm += merged_llm_rows(proj, gt, unmut_gt)
        gt_vs_llm += blind_spot_vs_llm_rows(proj, gt)
        t3 += t3_rows(proj, gt)
    write_csv(OUT / "blind_spot_merged.csv", merged)
    write_csv(OUT / "blind_spot_merged_llm.csv", merged_llm)
    write_csv(OUT / "blind_spot_gt_vs_llm.csv", gt_vs_llm)
    write_csv(OUT / "blind_spot_T3.csv", t3)

    # ---- paper tables (STD excluded as a deletion artifact) ----
    nonstd = [r for r in gt_vs_llm if r["artifact"] != "STD"]

    # T1: GT blind-spot breakdown, one row per (operator, project) — GT columns
    # are model-independent, so keep the first occurrence of each pair.
    seen, t1 = set(), []
    for r in nonstd:
        key = (r["operator"], r["project"])
        if key in seen:
            continue
        seen.add(key)
        t1.append({"operator": r["operator"], "project": r["project"], "n": r["N"],
                   "a": r["a_no_branch"], "b": r["b_branch_identical"],
                   "c": r["c_branch_differ"], "d": r["d_vanished"],
                   "GT_blind_pct": r["GT_blind_pct"], "GT_caught_pct": r["GT_caught_pct"]})
    t1.sort(key=lambda x: (x["operator"], x["project"]))

    # T2: LLM_mut_covered_% pivoted to one column per project, per (operator, model).
    projects = list(dict.fromkeys(r["project"] for r in nonstd))
    piv = defaultdict(dict)
    for r in nonstd:
        piv[(r["operator"], r["model"])][r["project"]] = r["LLM_mut_covered_pct"]
    t2 = []
    for (op, model), vals in sorted(piv.items()):
        row = {"operator": op, "model": model}
        for p in projects:
            row[f"{p}_LLM_mut_covered_pct"] = vals.get(p, "")
        t2.append(row)

    write_csv(OUT / "blind_spot_T1.csv", t1)
    write_csv(OUT / "blind_spot_T2.csv", t2)
    print(f"wrote {OUT}/blind_spot_merged.csv ({len(merged)} rows)")
    print(f"wrote {OUT}/blind_spot_merged_llm.csv ({len(merged_llm)} rows)")
    print(f"wrote {OUT}/blind_spot_gt_vs_llm.csv ({len(gt_vs_llm)} rows)")
    print(f"wrote {OUT}/blind_spot_T3.csv ({len(t3)} rows)")
    print(f"wrote {OUT}/blind_spot_T1.csv ({len(t1)} rows)  blind_spot_T2.csv ({len(t2)} rows)")


if __name__ == "__main__":
    main()

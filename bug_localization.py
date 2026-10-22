"""
bug_localization.py — RQ: can the reconstructed failing-test execution path
identify the real bug location, and do mutation-driven structural variations help?

Bug lines (ground truth) come from data/raw/buggy_lines.csv: per-line rows
(project, fault_id, file_path, line_number, is_fault_of_omission). Lines with
is_fault_of_omission == False are real buggy code in the BUGGY version (can be on
the path); omission lines (True) are missing-code faults with no line to cover —
versions whose buggy lines are ALL omissions are reported separately, not scored.
We trace the FIRST failing test, so versions with >1 failing test are dropped;
the failing-test count is joined from faulty_lines.json (the fixed-vs-buggy diff,
used here ONLY for that count).

Scope: Lang, Math, Chart (intersection of has-bug-lines and has-LLM-runs).
"Executed line" uses the EXPANDED LLM coverage (block reps propagated to member
lines) so non-boundary buggy lines count. GT coverage is already per-line.

The reconstructed trace is the BEST of a mutant's runs by method_recall (Lang has
3 runs -> best of 3; Math/Chart single run -> that run). No union.

Metrics (per project, model):
  #1 Bug_Recall = |Executed ∩ Buggy| / |Buggy|, on the MUTATED code (BR_mut), on the
                  UNMUTATED clean buggy code (BR_unmut), and on GT (BR_gt = ceiling);
                  delta_unmut_minus_mut = mutation impact (>0 ⇒ mutation hurt).
  #2 Hit-rate   = fraction of bugs whose trace covers >=1 buggy line (mut and unmut).
  #3 Reduction  = cand_lines (flagged lines in the buggy file) and cand_lines / all
                  method lines in that file.
  #4 Robustness = consensus_br (buggy lines covered by a MAJORITY of a version's
                  behaviorally-identical mutants) + stability_std (std across mutants).

Outputs: data/output/analysis/bug_localization/{versions.csv, summary.csv}.
  python bug_localization.py
"""

from __future__ import annotations

import csv
import json
import re
import statistics
from collections import defaultdict
from math import ceil
from pathlib import Path

import covTask
from analyze_failures import (
    fqn_to_path, entry_version, entry_coverage_keys, run_recalls,
    MODELS, preflight,
)
from cfg_blocks import BlockResolver
from expand_coverage import expand_run

PROJECTS_BL = ["Lang", "Math", "Chart", "Cli", "Csv"]
BUGGY_CSV = "data/raw/buggy_lines.csv"      # ground-truth buggy lines
FAULTY = "data/raw/faulty_lines.json"       # failing-test count (Lang/Math/Chart)
OUT = Path("data/output/analysis/bug_localization")


def _norm_path(p: str) -> str:
    """Strip source-root prefixes so buggy_lines paths (e.g. Cli 'src/java/...',
    Csv 'src/main/java/...') match fqn_to_path output ('org/.../Class.java')."""
    return re.sub(r"^(?:src/(?:main|test)/java/|src/java/|source/|main/java/|src/)", "", p)


# --------------------------------------------------------------------------- #
# Bug lines
# --------------------------------------------------------------------------- #
def load_buggy():
    """version -> {buggy:set((file,line)), omission:set, files:set, n_tests:int,
    omission_only:bool}. Buggy lines come from buggy_lines.csv; only lines with
    is_fault_of_omission == False have executable code (can be on the path).
    Failing-test count: faulty_lines.json where present (Lang/Math/Chart), else
    <Proj>_test_def.json's num_failed_tests (covers Cli/Csv)."""
    n_tests = {f"{x['project']}-{x['bugId']}": len(x.get("failingTests", []))
               for x in json.load(open(FAULTY))}
    for p in PROJECTS_BL:                       # fill gaps (Cli/Csv, any missing)
        tdf = Path(f"data/raw/{p}_test_def.json")
        if tdf.exists():
            for x in json.load(open(tdf)):
                n_tests.setdefault(x["project_bug_name"], x["num_failed_tests"])
    out = {}
    for r in csv.DictReader(open(BUGGY_CSV)):
        v = r["fault_id"]
        d = out.setdefault(v, {"buggy": set(), "omission": set(), "files": set(),
                               "project": r["project"], "n_tests": n_tests.get(v, 1)})
        fpath = _norm_path(r["file_path"])
        d["files"].add(fpath)
        cell = (fpath, int(r["line_number"]))
        if r["is_fault_of_omission"] == "True":
            d["omission"].add(cell)             # missing-code fault: no line to cover
        else:
            d["buggy"].add(cell)                # real buggy code line
    for d in out.values():
        d["omission_only"] = not d["buggy"]
    return out


def executed_lines(cov: dict) -> set:
    """{method: [line|hits...]} -> set((file, line))."""
    out = set()
    if not isinstance(cov, dict):
        return out
    for sig, entries in cov.items():
        fp = fqn_to_path(sig)
        if not isinstance(entries, list):
            continue
        for e in entries:
            if isinstance(e, str):
                ln = e.split("|", 1)[0].strip()
                if ln.isdigit():
                    out.add((fp, int(ln)))
    return out


def recall(executed: set, buggy: set) -> float:
    return len(executed & buggy) / len(buggy) if buggy else float("nan")


# --------------------------------------------------------------------------- #
# Per (project, model)
# --------------------------------------------------------------------------- #
def best_executed(entry, gt_cov, runs, version, resolver):
    """Executed (file,line) set of the BEST run (highest method_recall; ties ->
    earliest) for this mutant. Single-run projects reduce to that one run; Lang
    (3 runs) -> best of 3."""
    if len(runs) == 1:
        pk = runs[0][0]
    else:
        def mr(r):
            v = run_recalls(gt_cov, entry[r[0]])["method_recall"]
            return v if v == v else -1.0
        pk = max(runs, key=mr)[0]
    return executed_lines(expand_run(
        entry[pk], gt_cov,
        marker_fn=lambda s, _v=version: resolver.true_markers(_v, s, None)))


def unmut_executed(unmut_entry, gtk, slug, version, resolver):
    """Executed (file,line) set of the UNMUTATED (clean buggy code) reconstruction,
    or None if this model produced no unmutated coverage for the version."""
    pk = f"{unmut_entry['mutant_id']}_unmutated_{slug}_method_coverage"
    pred = unmut_entry.get(pk)
    if not isinstance(pred, dict) or not pred:
        return None
    return executed_lines(expand_run(
        pred, unmut_entry.get(gtk, {}),
        marker_fn=lambda s, _v=version: resolver.true_markers(_v, s, None)))


def analyze(project, slug, resolver, faulty, scope_cache):
    mj = f"data/output/{project}_Method_Coverage_{slug}.json"
    if not Path(mj).exists():
        return [], None
    data = json.load(open(mj))

    # eligible versions of this project: single failing test + has buggy exec lines
    eligible = {v for v, f in faulty.items()
                if f["project"] == project and f["n_tests"] == 1
                and f["buggy"] and not f["omission_only"]}

    # group mutated entries by version; locate the unmutated entry per version
    by_ver = defaultdict(list)
    unmut = {}
    for e in data:
        src, gtk, runs = entry_coverage_keys(e)
        if not runs:
            continue
        v = entry_version(e.get("mutant_id", ""))
        if v not in eligible:
            continue
        if src == "mutated":
            by_ver[v].append((e, gtk, runs))
        elif src == "unmutated":
            unmut[v] = (e, gtk)

    ver_rows = []
    for v in sorted(by_ver):
        B = faulty[v]["buggy"]
        files = faulty[v]["files"]
        if v not in scope_cache:
            scope_cache[v] = program_scope(resolver, v, files)
        scope = scope_cache[v]

        per_mut_br, per_mut_hit, per_mut_cand = [], [], []
        gt_brs, consensus = [], defaultdict(int)
        n_mut = 0
        for e, gtk, runs in by_ver[v]:
            gt_cov = e.get(gtk, {})
            E_llm = best_executed(e, gt_cov, runs, v, resolver)  # best of the mutant's runs
            E_gt = executed_lines(gt_cov)
            n_mut += 1
            per_mut_br.append(recall(E_llm, B))
            per_mut_hit.append(1.0 if (E_llm & B) else 0.0)
            per_mut_cand.append(len({l for (f, l) in E_llm if f in files}))
            gt_brs.append(recall(E_gt, B))
            for b in (E_llm & B):
                consensus[b] += 1

        if not n_mut:
            continue
        # unmutated (clean buggy code) reconstruction — mutation-impact baseline
        br_unmut, hit_unmut = float("nan"), float("nan")
        if v in unmut:
            ue, ugtk = unmut[v]
            E_u = unmut_executed(ue, ugtk, slug, v, resolver)
            if E_u is not None:
                br_unmut = recall(E_u, B)
                hit_unmut = 1.0 if (E_u & B) else 0.0

        maj = ceil(n_mut / 2)
        consensus_br = sum(1 for b in B if consensus[b] >= maj) / len(B)
        cand = statistics.mean(per_mut_cand)
        ver_rows.append({
            "project": project, "model": slug, "version": v,
            "buggy_lines": len(B), "mutants": n_mut,
            "BR_llm": statistics.mean(per_mut_br),               # #1 mutated (majority)
            "BR_unmut": br_unmut,                                # clean buggy code
            "BR_gt": statistics.mean(gt_brs),                    # #1 ceiling
            "hit_single": statistics.mean(per_mut_hit),          # #2 mutated
            "hit_unmut": hit_unmut,                              # #2 unmutated
            "cand_lines": cand,                                  # #3 suspect size
            "reduction": cand / len(scope) if scope else float("nan"),  # #3
            "consensus_br": consensus_br,                        # #4 majority agree
            "stability_std": statistics.pstdev(per_mut_br) if n_mut > 1 else 0.0,
        })

    n_no_cov = len(eligible) - len(by_ver)
    return ver_rows, {"eligible": len(eligible), "evaluated": len(by_ver),
                      "no_coverage": n_no_cov}


def program_scope(resolver, version, files):
    """All (file, line) of methods in `files` for this version's callgraph."""
    bodies = resolver.callgraph["method_bodies_by_version"].get(version, {})
    sl = resolver.callgraph["method_start_lines_by_version"].get(version, {})
    scope = set()
    for sig, body in bodies.items():
        fp = fqn_to_path(sig)
        if fp not in files:
            continue
        start = sl.get(sig, 1)
        for i in range(body.count("\n") + 1):
            scope.add((fp, start + i))
    return scope


def _mean(xs):
    xs = [x for x in xs if x == x]
    return round(sum(xs) / len(xs), 4) if xs else float("nan")


def main():
    preflight(covTask.DEFAULT_SERVER)
    faulty = load_buggy()
    # inserts-only / multi-test counts for the caveat
    for p in PROJECTS_BL:
        vs = [f for v, f in faulty.items() if f["project"] == p]
        print(f"{p}: {len(vs)} bug versions | "
              f"multi-test {sum(1 for f in vs if f['n_tests']>1)} | "
              f"omission-only {sum(1 for f in vs if f['omission_only'])} | "
              f"eligible {sum(1 for f in vs if f['n_tests']==1 and f['buggy'] and not f['omission_only'])}")

    OUT.mkdir(parents=True, exist_ok=True)
    all_ver, summary = [], []
    for project in PROJECTS_BL:
        cg = f"data/raw/{project}-all_methods.json"
        if not Path(cg).exists():
            print(f"⚠ skip {project}: {cg} missing")
            continue
        resolver = BlockResolver(cg, server=covTask.DEFAULT_SERVER)
        scope_cache = {}
        for slug in MODELS:
            rows, meta = analyze(project, slug, resolver, faulty, scope_cache)
            if meta is None:
                continue
            all_ver.extend(rows)
            print(f"  {project}/{slug}: {len(rows)} versions evaluated "
                  f"({meta['no_coverage']} eligible had no coverage)")
            paired = [(r["BR_unmut"], r["BR_llm"]) for r in rows
                      if isinstance(r["BR_unmut"], float) and r["BR_unmut"] == r["BR_unmut"]]
            summary.append({
                "project": project, "model": slug,
                "versions": len(rows), "no_coverage": meta["no_coverage"],
                "BR_mut": _mean([r["BR_llm"] for r in rows]),
                "BR_unmut": _mean([r["BR_unmut"] for r in rows]),
                "delta_unmut_minus_mut": round(_mean([u - m for u, m in paired]), 4)
                                         if paired else float("nan"),
                "BR_gt_ceiling": _mean([r["BR_gt"] for r in rows]),
                "hit_mut": _mean([r["hit_single"] for r in rows]),
                "hit_unmut": _mean([r["hit_unmut"] for r in rows]),
                "cand_lines": _mean([r["cand_lines"] for r in rows]),
                "reduction": _mean([r["reduction"] for r in rows]),
                "consensus_br": _mean([r["consensus_br"] for r in rows]),
                "stability_std": _mean([r["stability_std"] for r in rows]),
            })

    if all_ver:
        cols = list(all_ver[0].keys())
        with open(OUT / "versions.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(all_ver)
    if summary:
        cols = list(summary[0].keys())
        with open(OUT / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(summary)
    print(f"\n✓ wrote {OUT}/summary.csv ({len(summary)} rows) + versions.csv ({len(all_ver)} rows)")


if __name__ == "__main__":
    main()

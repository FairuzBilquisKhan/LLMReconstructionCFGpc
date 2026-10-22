"""
analyze_completed.py — run the full analyze_failures.py analysis, but ONLY over
runs where the LLM finished its reasoning BEFORE the iteration cap (i.e. the run
did NOT hit max iterations).

"Reached the cap" is detected from the run logs: a capped run prints
    ⚠ Reached max iterations (N)
in its `Mutation ID:` section. A run is "completed" (kept) iff its section has
NO such marker. We build a {(project, model, mutant_id): {run: completed?}} index
from `<Proj>_results/` logs, then drive analyze_failures.analyze_model with a
run_filter that keeps only completed runs.

Run-number note: log filenames use run0/run1/...; coverage keys are remapped per
project (Lang run_1/2/3 ↔ run1/2/3; Math run_0 ↔ run0; Cli/Csv/Gson run_1 ↔ run0).
Unmutated runs are now multi-run too (..._unmutated_run<N>_<model>.txt, keyed
'<ver>b_unmutated_<model>_run_<N>_method_coverage'); their run number is parsed
the same way and matched exactly. The filter matches the coverage run exactly when
present, else (single logged run) uses that one — so the remap is handled. A mutant
with no/ambiguous log is dropped (we only keep CONFIRMED-completed runs).

Outputs mirror analyze_failures under data/output/analysis_completed/ (per-model
dirs + a combined summary_all.csv).

  python analyze_completed.py
"""

from __future__ import annotations

import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import covTask
from analyze_failures import (
    PROJECTS, MODELS, preflight, BlockResolver, load_mutator_index,
    analyze_model, _write_csv,
)

# Log filenames:
#   mutated:           ..._run<N>_<model>.txt
#   unmutated (new):   ..._unmutated_run<N>_<model>.txt   (multi-run, --run-number N)
#   unmutated (legacy):..._unmutated_<model>.txt          (single run, no number)
# The optional 'unmutated_' is consumed so <tok> is the run token (run<N> or, for
# legacy, 'unmutated') and <model> is never polluted with a leading 'run<N>_'.
FNAME_RE = re.compile(r"_(?:unmutated_)?(?P<tok>run\d+|unmutated)_(?P<model>.+)\.txt$")
CAP_MARKER = "Reached max iterations"
OUT_ROOT = "data/output/analysis_completed"


def build_completed_index():
    """{(project, model, mutant_id): {run_label: completed_bool}} from the logs."""
    idx: dict = {}
    for project in PROJECTS:
        pdir = f"{project}_results_overload_fix"
        if not os.path.isdir(pdir):
            continue
        out = subprocess.run(
            ["grep", "-rHE", f"Mutation ID:|{CAP_MARKER}", pdir],
            capture_output=True, text=True,
        ).stdout
        by_path = defaultdict(list)
        for line in out.splitlines():
            path, sep, rest = line.partition(":")
            if sep:
                by_path[path].append(rest)

        sections = 0
        for path, lines in by_path.items():
            fm = FNAME_RE.search(os.path.basename(path))
            if not fm:
                continue
            tok, model = fm.group("tok"), fm.group("model")
            run = "unmutated" if tok == "unmutated" else tok[3:]   # run0 -> "0"
            cur_mid, capped = None, False
            for content in lines:
                if "Mutation ID:" in content:
                    if cur_mid is not None:
                        idx.setdefault((project, model, cur_mid), {})[run] = not capped
                        sections += 1
                    cur_mid = content.split("Mutation ID:", 1)[1].strip()
                    capped = False
                elif CAP_MARKER in content:
                    capped = False
            if cur_mid is not None:
                idx.setdefault((project, model, cur_mid), {})[run] = not capped
                sections += 1
        print(f"  {project}: {sections} run-sections parsed")
    return idx


def make_filter(idx, project, model):
    def keep(mid, run_label):
        # Unmutated coverage entries are keyed '<ver>b', but their run logs print
        # `Mutation ID: <ver>_unmutated` — alias so the index lookup matches. This
        # holds for ANY run_label (numeric run '<N>' for the new multi-run keys, or
        # 'unmutated' for legacy single-run keys), so key off the mid shape, not the
        # run label.
        if re.match(r"^[A-Za-z]+-\d+b$", mid):
            mid = mid[:-1] + "_unmutated"
        runs_map = idx.get((project, model, mid))
        if not runs_map:
            return False                      # no log → can't confirm completed
        if run_label in runs_map:
            return runs_map[run_label]        # exact run match (Lang, Math)
        if len(runs_map) == 1:
            return next(iter(runs_map.values()))  # single logged run (run remap)
        return False                          # ambiguous → drop
    return keep


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=None,
                    help="restrict to these model slugs (default: all of MODELS)")
    args = ap.parse_args()
    models = args.models if args.models else MODELS

    server = covTask.DEFAULT_SERVER
    preflight(server)

    print("Building completed-run index from logs ...")
    idx = build_completed_index()
    # quick completed-rate report
    by_pm = defaultdict(lambda: [0, 0])
    for (project, model, _mid), runs_map in idx.items():
        for completed in runs_map.values():
            by_pm[(project, model)][1] += 1
            if completed:
                by_pm[(project, model)][0] += 1
    print("\nCompleted (finished before cap) / total logged runs:")
    for (project, model), (c, t) in sorted(by_pm.items()):
        print(f"  {project:5s} {model:46s} {c:6d}/{t:<6d} ({100*c//max(t,1)}%)")

    summary = []
    for project in PROJECTS:
        callgraph = f"data/raw/{project}-all_methods_new.json"
        if not Path(callgraph).exists():
            continue
        mutator_json = f"data/raw/{project}_mutation_info.json"
        resolver = BlockResolver(callgraph, server=server)
        mut_index = load_mutator_index(mutator_json) if Path(mutator_json).exists() else {}
        for slug in models:
            model_json = f"data/output/{project}_Method_Coverage_{slug}.json"
            if not Path(model_json).exists():
                continue
            print("\n" + "=" * 70 + f"\n### {project} / {slug}  (completed runs only)\n" + "=" * 70)
            rows = analyze_model(
                resolver, mut_index, model_json, OUT_ROOT, None, True,
                {"mutated", "unmutated"}, run_filter=make_filter(idx, project, slug),
            )
            for r in rows:
                summary.append({"project": project, "model": slug, **r})

    if summary:
        out = Path(OUT_ROOT)
        out.mkdir(parents=True, exist_ok=True)
        spath = out / "summary_all.csv"
        rows = list(summary)
        # When scoped to a subset of models, preserve the other models' rows
        # already in summary_all.csv instead of clobbering them.
        if args.models and spath.exists():
            import csv as _csv
            run_set = set(models)
            existing = [r for r in _csv.DictReader(open(spath))
                        if r.get("model") not in run_set]
            rows = existing + rows
        keys: list = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        rows = [{k: r.get(k, "") for k in keys} for r in rows]
        _write_csv(spath, rows)
        print(f"\n✓ completed-only summary: {spath}  ({len(summary)} new rows, "
              f"{len(rows)} total)")


if __name__ == "__main__":
    main()

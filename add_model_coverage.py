"""
add_model_coverage.py — annotate the mutation-info JSONs with coverage flags.

For each mutation in data/raw/<proj>_mutation_info.json, insert (right after the
existing "after" key):

  "gt_covered": 1|0
      1 iff the mutated line appears in the GROUND-TRUTH coverage of the
      mutation's target_file, for that mutant_id.

  "<model>_covered": 1|0          (only emitted when gt_covered == 1)
      1 iff the model predicts the mutated line executes, by MAJORITY VOTE over
      the model's runs, judged on the EXPANDED per-line coverage (marker-only
      predictions expanded with tree-climber true markers, so an interior line
      of a predicted block counts). "At least half the runs" — i.e. >=2 of 3 for
      Lang, the single run for Math.

"Covered by a coverage map" means: the line appears in the coverage of a method
whose class maps to the mutation's target_file. Same rule for GT and models, so
the flags are directly comparable (gt=1,model=0 is a miss; gt=1,model=1 a hit).
The files are rewritten in place (atomic temp + rename).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import covTask
from analyze_failures import GT_KEY, RUN_KEY_RE, fqn_to_path, line_set, preflight
from callgraph_tools import _bug_version_from_mutation_id
from cfg_blocks import BlockResolver
from expand_coverage import expand_run

VENDOR_PREFIXES = ("mistralai-", "RedHatAI-", "neuralmagic-", "google-",
                   "codellama-", "Qwen-")


def pretty(suffix: str) -> str:
    """File suffix -> display model name used in the flag key (matches the
    user's example: 'google-gemma-3-12b-it' -> 'gemma-3-12b-it')."""
    for p in VENDOR_PREFIXES:
        if suffix.startswith(p):
            return suffix[len(p):]
    return suffix


def coverage_by_file(method_cov: dict) -> dict:
    """{target_file -> set(int line)} from a method_coverage / expanded dict."""
    out = defaultdict(set)
    if not isinstance(method_cov, dict):
        return out
    for sig, entries in method_cov.items():
        if not isinstance(entries, list):
            continue
        f = fqn_to_path(sig)
        for e in entries:
            if isinstance(e, str):
                for ln in line_set(e):
                    if ln.isdigit():
                        out[f].add(int(ln))
    return out


def atomic_write_json(path: str, data) -> None:
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def process(proj: str, callgraph: str, server: str, use_markers: bool) -> None:
    mi_path = f"data/raw/{proj}_mutation_info.json"
    mi = json.load(open(mi_path))

    # Canonical ground truth: base coverage file.
    base = json.load(open(f"data/output/{proj}_Method_Coverage.json"))
    gt_by_mid = {e["mutant_id"]: e.get("method_coverage", {}) for e in base}
    gt_file_idx = {mid: coverage_by_file(mc) for mid, mc in gt_by_mid.items()}

    # Prediction-boundary expansion by default (matches expand_coverage's own
    # default, consistent across projects, no tree-climber dependency). Marker-
    # accurate expansion is opt-in via use_markers but is conservative and
    # unreliable where tree-climber cannot parse the body (common for Math).
    resolver = BlockResolver(callgraph, server=server) if use_markers else None

    # Per-model raw predictions, keyed by mutant_id.
    model_files = sorted(
        f for f in glob.glob(f"data/output/{proj}_Method_Coverage_*.json")
        if ".lock" not in f and "expanded" not in f
    )
    model_runs, model_order = {}, []
    for f in model_files:
        name = pretty(f.split("_Method_Coverage_")[1][:-len(".json")])
        model_runs[name] = {e["mutant_id"]: e for e in json.load(open(f))}
        model_order.append(name)
    print(f"[{proj}] models: {model_order}")

    # Majority-expanded coverage cache: (model, mid) -> {file -> set(lines)}.
    maj_cache: dict = {}

    def majority_cover(model: str, mid: str) -> dict:
        key = (model, mid)
        if key in maj_cache:
            return maj_cache[key]
        result = defaultdict(set)
        entry = model_runs[model].get(mid)
        run_keys = [k for k in (entry or {}) if RUN_KEY_RE.match(k)]
        if entry is None or not run_keys:
            maj_cache[key] = result
            return result
        gt_run = gt_by_mid.get(mid, entry.get(GT_KEY, {}))
        version = _bug_version_from_mutation_id(mid)

        marker_fn = None
        if resolver is not None:
            def marker_fn(sig, _v=version, _m=mid):
                return resolver.true_markers(_v, sig, _m)

        n = len(run_keys)
        counts = defaultdict(int)                       # (file, line) -> #runs
        for rk in run_keys:
            expanded = expand_run(entry[rk], gt_run, marker_fn=marker_fn)
            for f2, lines in coverage_by_file(expanded).items():
                for ln in lines:
                    counts[(f2, ln)] += 1
        for (f2, ln), c in counts.items():
            if 2 * c >= n:                              # >= half the runs
                result[f2].add(ln)
        maj_cache[key] = result
        return result

    n_mut = gt1 = 0
    model_hits = defaultdict(int)
    mutants = [m for el in mi for m in el.get("mutants", [])]
    for i, m in enumerate(mutants, 1):
        if i % 500 == 0 or i == len(mutants):
            cache = len(resolver._cfg_cache) if resolver is not None else 0
            print(f"  [{proj}] {i}/{len(mutants)} mutants  (cfg cache {cache})")
        mid = m["mutant_id"]
        gfi = gt_file_idx.get(mid, {})
        for mut in m.get("mutations", []):
            # Idempotent: drop any prior flags (handles model-set drift) so the
            # refreshed flags reflect exactly the current model files.
            for k in [k for k in mut if k.endswith("_covered")]:
                del mut[k]
            n_mut += 1
            tf, line = mut.get("target_file", ""), mut.get("line", "")
            covered = line.isdigit() and int(line) in gfi.get(tf, set())
            mut["gt_covered"] = 1 if covered else 0
            if not covered:
                continue
            gt1 += 1
            ln = int(line)
            for model in model_order:
                hit = ln in majority_cover(model, mid).get(tf, set())
                mut[f"{model}_covered"] = 1 if hit else 0
                model_hits[model] += int(hit)

    atomic_write_json(mi_path, mi)
    print(f"[{proj}] wrote {mi_path}: {n_mut} mutations, gt_covered=1: {gt1}")
    for model in model_order:
        rate = 100 * model_hits[model] / gt1 if gt1 else 0
        print(f"    {model:42s} covered {model_hits[model]:5d}/{gt1} = {rate:5.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--projects", nargs="+", default=["Lang", "Math"])
    ap.add_argument("--server", default=covTask.DEFAULT_SERVER)
    ap.add_argument("--markers", action="store_true",
                    help="Use marker-accurate (tree-climber) expansion instead of "
                         "the default prediction-boundary expansion.")
    args = ap.parse_args()
    if args.markers:
        preflight(args.server)
    for proj in args.projects:
        process(proj, f"data/raw/{proj}-all_methods.json", args.server,
                use_markers=args.markers)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""eval_sft_metrics.py — method / line / branch confusion matrices and metrics
(TP, FP, FN, TN, precision, recall, F1, accuracy) for a model's predictions.

Reuses analyze_failures.py's own primitives (bare_method_name, line_set,
branch_set, INITIALIZER_NAMES) so the RECALL column reproduces the numbers
analyze_completed.py already prints. Nothing in the existing scoring code is
modified — CLAUDE.md treats it as high-risk because it feeds published numbers.

The three levels, and where a negative class comes from
------------------------------------------------------
Recall only needs positives. Precision needs FP, and TN/accuracy need a
UNIVERSE of things that could have been predicted. That universe differs per
level, and for one level it does not exist in the data:

  METHOD  universe = bare method names in the callgraph for this bug version
          (what the agent could have fetched).
            TP = GT n pred      FP = pred \\ GT
            FN = GT \\ pred      TN = callgraph \\ (GT u pred)
          Reported per run, then micro-summed.

  LINE    universe = the source lines of each matched method's body, taken from
          the callgraph 'lines' range. Blank lines and brace-/comment-only lines
          are excluded (--strict-lines, on by default) since they can never be
          "executed" and would otherwise inflate TN and accuracy.
            TP/FP/FN from the line sets; TN = body lines \\ (GT u pred)

  BRANCH  TP/FP/FN only. GT enumerates every condition on EXECUTED conditional
          lines (including ones with 0/2 coverage), but conditions on lines that
          never executed appear nowhere in the data. So the negative class is
          unobservable and TN/accuracy are NOT reported. Reporting them would
          require statically enumerating conditions per the paper's branch rule;
          say the word and that can be added.

Macro vs micro
--------------
analyze_failures reports line/branch recall MACRO-averaged over matched methods,
then averaged over runs. Confusion cells are counts, so they only sum micro. Both
are printed: 'recall' is the micro value implied by the cells, 'recall_macro'
reproduces analyze_failures. They will differ — that is expected, not a bug.

Usage
-----
    python eval_sft_metrics.py --project Lang \\
        --model navbench-gemma3-12b-sft --model google-gemma-3-12b-it

    python eval_sft_metrics.py --project Lang --all \\
        --out-csv data/output/analysis/sft_confusion.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Dict, List, Set

from analyze_failures import (
    RUN_KEY_RE, bare_method_name, branch_set, line_set, INITIALIZER_NAMES,
)
from callgraph_tools import load_callgraph, _bug_version_from_mutation_id

LEVELS = ("method", "line", "branch")
NAN = float("nan")

# A line that can never be "executed": empty, or only braces/parens/semicolons,
# or a pure comment. Used to keep the line-level TN honest.
_NONCODE = re.compile(r"^\s*(//.*|/\*.*|\*.*|\*/|[{}();]*)\s*$")


def is_mutated_key(k: str) -> bool:
    """RUN_KEY_RE matches BOTH mutated and unmutated coverage keys:
        mutated    '<model>_run_<N>_method_coverage'
        unmutated  '<ver>b_unmutated_<model>_run_<N>_method_coverage'
    Pooling them silently mixes two experimental conditions, so mutated runs are
    those without the '_unmutated_' marker.
    """
    return RUN_KEY_RE.match(k) is not None and "_unmutated_" not in k


def _new():
    return {"tp": 0, "fp": 0, "fn": 0, "tn": 0}


def metrics(c: Dict[str, int], has_tn: bool = True) -> Dict[str, float]:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    prec = tp / (tp + fp) if (tp + fp) else NAN
    rec = tp / (tp + fn) if (tp + fn) else NAN
    f1 = (2 * prec * rec / (prec + rec)
          if prec == prec and rec == rec and (prec + rec) else NAN)
    acc = NAN
    if has_tn:
        tot = tp + fp + fn + tn
        acc = (tp + tn) / tot if tot else NAN
    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": acc}


def names_bare(cov: dict) -> Set[str]:
    out = set()
    if isinstance(cov, dict):
        for m in cov:
            n = bare_method_name(m)
            if n not in INITIALIZER_NAMES:
                out.add(n)
    return out


def by_bare(cov: dict, sig_fn) -> Dict[str, set]:
    out: Dict[str, set] = {}
    if not isinstance(cov, dict):
        return out
    for method, entries in cov.items():
        n = bare_method_name(method)
        if n in INITIALIZER_NAMES or not isinstance(entries, list):
            continue
        b = out.setdefault(n, set())
        for e in entries:
            if isinstance(e, str):
                b |= sig_fn(e.strip())
    return out


class LineUniverse:
    """Executable-ish source lines per (version, bare method name)."""

    def __init__(self, callgraph_path: str, strict: bool = True):
        buf = StringIO()
        with redirect_stdout(buf):
            cg = load_callgraph(callgraph_path)
        self.strict = strict
        self.by_ver: Dict[str, Dict[str, Set[int]]] = {}
        self.names_by_ver: Dict[str, Set[str]] = {}
        bodies = cg.get("method_bodies_by_version", {})
        starts = cg.get("method_start_lines_by_version", {})
        for ver, meths in bodies.items():
            per: Dict[str, Set[int]] = {}
            nms: Set[str] = set()
            sl = starts.get(ver, {})
            for sig, body in meths.items():
                n = bare_method_name(sig)
                if n in INITIALIZER_NAMES:
                    continue
                nms.add(n)
                s = sl.get(sig, 1)
                acc = per.setdefault(n, set())
                for i, ln in enumerate(body.splitlines()):
                    if strict and _NONCODE.match(ln):
                        continue
                    acc.add(s + i)
            self.by_ver[ver] = per
            self.names_by_ver[ver] = nms

    def lines(self, ver: str, name: str) -> Set[int]:
        return self.by_ver.get(ver, {}).get(name, set())

    def methods(self, ver: str) -> Set[str]:
        return self.names_by_ver.get(ver, set())


def score_file(path: str, uni: LineUniverse, run_key: str | None = None) -> dict:
    cells = {lv: _new() for lv in LEVELS}
    macro = {lv: [] for lv in LEVELS}
    n_runs = n_empty = n_no_universe = 0

    for rec in json.load(open(path)):
        mid = rec.get("mutant_id", "")
        gt_cov = rec.get("method_coverage") or {}
        if not gt_cov:
            continue
        ver = _bug_version_from_mutation_id(mid)

        for key in rec:
            if not is_mutated_key(key):
                continue
            if run_key and key != run_key:
                continue
            pred_cov = rec[key]
            if not isinstance(pred_cov, dict):
                continue
            if not pred_cov:
                n_empty += 1
                continue
            n_runs += 1

            # ---- method level -------------------------------------------
            g, p = names_bare(gt_cov), names_bare(pred_cov)
            pool = uni.methods(ver)
            if not pool:
                n_no_universe += 1
            tp, fp, fn = len(g & p), len(p - g), len(g - p)
            cells["method"]["tp"] += tp
            cells["method"]["fp"] += fp
            cells["method"]["fn"] += fn
            cells["method"]["tn"] += max(0, len(pool - (g | p)))
            if g:
                macro["method"].append(tp / len(g))

            matched = g & p

            # ---- line level ---------------------------------------------
            gl, pl = by_bare(gt_cov, line_set), by_bare(pred_cov, line_set)
            for n in matched:
                gs = {int(x) for x in gl.get(n, set()) if str(x).isdigit()}
                ps = {int(x) for x in pl.get(n, set()) if str(x).isdigit()}
                if not gs:
                    continue
                body = uni.lines(ver, n)
                cells["line"]["tp"] += len(gs & ps)
                cells["line"]["fp"] += len(ps - gs)
                cells["line"]["fn"] += len(gs - ps)
                if body:
                    cells["line"]["tn"] += len(body - (gs | ps))
                macro["line"].append(len(gs & ps) / len(gs))

            # ---- branch level (no TN: see module docstring) --------------
            gb, pb = by_bare(gt_cov, branch_set), by_bare(pred_cov, branch_set)
            for n in matched:
                gs, ps = gb.get(n, set()), pb.get(n, set())
                if not gs:
                    continue
                cells["branch"]["tp"] += len(gs & ps)
                cells["branch"]["fp"] += len(ps - gs)
                cells["branch"]["fn"] += len(gs - ps)
                macro["branch"].append(len(gs & ps) / len(gs))

    out = {"runs": n_runs, "empty": n_empty, "no_method_universe": n_no_universe}
    for lv in LEVELS:
        m = metrics(cells[lv], has_tn=(lv != "branch"))
        vals = macro[lv]
        m["recall_macro"] = sum(vals) / len(vals) if vals else NAN
        out[lv] = dict(cells[lv], **m)
    return out


def _f(v):
    return "    n/a" if v != v else f"{v:7.4f}"


def report(name: str, r: dict) -> None:
    print("=" * 92)
    print(f"MODEL: {name}   runs={r['runs']}  empty={r['empty']}")
    print("=" * 92)
    print(f"{'level':<8} {'TP':>8} {'FP':>8} {'FN':>8} {'TN':>10} "
          f"{'Prec':>8} {'Rec':>8} {'F1':>8} {'Acc':>8} {'Rec(macro)':>11}")
    print("-" * 92)
    for lv in LEVELS:
        c = r[lv]
        tn = "     n/a" if lv == "branch" else f"{c['tn']:>10}"
        print(f"{lv:<8} {c['tp']:>8} {c['fp']:>8} {c['fn']:>8} {tn} "
              f"{_f(c['precision'])} {_f(c['recall'])} {_f(c['f1'])} "
              f"{_f(c['accuracy'])} {_f(c['recall_macro'])}")
    print()
    print("  Rec(macro) reproduces analyze_failures (macro over matched methods,")
    print("  then over runs). Rec is the micro value implied by the cells.")
    print("  branch TN/accuracy omitted: conditions on never-executed lines are")
    print("  absent from the data, so the negative class is unobservable.")
    print()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default="Lang")
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--callgraph", default=None)
    ap.add_argument("--run", default=None,
                    help="score only this run number (e.g. 0). Without it ALL "
                         "run keys in the file are pooled -- unfair if one model "
                         "has 3 repeats and another has 1.")
    ap.add_argument("--loose-lines", action="store_true",
                    help="count blank/brace-only lines in the line-level TN "
                         "universe (inflates accuracy; off by default)")
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args()

    proj = args.project
    cg = args.callgraph or f"data/raw/{proj}-all_methods.json"
    if not Path(cg).exists():
        print(f"callgraph not found: {cg}", file=sys.stderr)
        return 2

    if args.all:
        files = sorted(f for f in glob.glob(f"data/output/{proj}_Method_Coverage_*.json")
                       if not f.endswith("_expanded.json"))
    elif args.model:
        files = [f"data/output/{proj}_Method_Coverage_{m}.json" for m in args.model]
    else:
        print("give --model <name> (repeatable) or --all", file=sys.stderr)
        return 2

    missing = [f for f in files if not Path(f).exists()]
    if missing:
        for f in missing:
            print(f"missing: {f}", file=sys.stderr)
        return 2

    print(f"building line/method universe from {cg} ...", file=sys.stderr)
    uni = LineUniverse(cg, strict=not args.loose_lines)

    rows = []
    for f in files:
        name = Path(f).stem.replace(f"{proj}_Method_Coverage_", "")
        keys = sorted({k for rec in json.load(open(f)) for k in rec
                       if is_mutated_key(k)})
        run_key = None
        if args.run is not None:
            want = f"_run_{args.run}_method_coverage"
            run_key = next((k for k in keys if k.endswith(want)), None)
            if run_key is None:
                print(f"!! {name}: no run {args.run}; has {keys}", file=sys.stderr)
                continue
        elif len(keys) > 1:
            print(f"!! {name}: pooling {len(keys)} runs {keys} -- pass --run N "
                  f"to compare like with like", file=sys.stderr)
        r = score_file(f, uni, run_key)
        report(f"{name}" + (f"  [{run_key}]" if run_key else f"  [{len(keys)} run(s)]"), r)
        for lv in LEVELS:
            rows.append({"project": proj, "model": name, "level": lv,
                         **{k: r[lv][k] for k in
                            ("tp", "fp", "fn", "tn", "precision", "recall",
                             "f1", "accuracy", "recall_macro")},
                         "runs": r["runs"], "empty": r["empty"]})

    if args.out_csv and rows:
        Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"CSV: {args.out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

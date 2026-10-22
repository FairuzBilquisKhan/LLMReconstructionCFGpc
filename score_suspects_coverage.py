#!/usr/bin/env python3
"""score_suspects_coverage.py — coverage quality of the four suspects arms.

The suspects sweep ran UNMUTATED bug versions, and main.py only writes coverage
onto an existing '<ver>b' ground-truth entry -- which the mutant-keyed scratch
file does not have -- so nothing landed in the GT json. The predictions are
still fully recoverable: every COVERAGE block the model emitted is in the
trajectory step responses, so they are re-parsed here with graph_nodes'
own _parse_method_coverage (the same parser the runtime uses).

Ground truth: data/raw/Lang_Method_Coverage_unmutated.json, keyed '<ver>_original'.

Metrics (analyze_failures definitions, so they match published numbers):
    method recall / precision / F1   bare-name matching, initializers excluded
    line recall (raw)                macro over name-matched methods
    line recall (expanded)           after expand_coverage turns marker-only
                                     predictions into per-line coverage
    branch recall                    macro over name-matched methods

    python score_suspects_coverage.py
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys

import numpy as np

from analyze_failures import run_recalls, method_confusion
from expand_coverage import expand_method_coverage
from graph_nodes import _parse_method_coverage

GT_PATH = "data/raw/{p}_Method_Coverage_unmutated.json"


def load_gt(project: str) -> dict:
    out = {}
    for rec in json.load(open(GT_PATH.format(p=project))):
        mid = rec.get("mutant_id", "")
        ver = mid.split("_")[0]
        cov = rec.get("method_coverage") or {}
        if ver and cov:
            out[ver] = cov
    return out


def rebuild_coverage(traj: dict) -> dict:
    """Replay the model's COVERAGE blocks out of the recorded responses.

    Mirrors parse_response_node: iteration 1 is skipped, because at that point
    no method body has been returned yet and any block must be fabricated.
    """
    cov: dict = {}
    for st in traj.get("steps") or []:
        if st.get("step", 1) <= 1:
            continue
        parsed, _ = _parse_method_coverage(st.get("response") or "", [])
        if parsed:
            cov.update(parsed)
    return cov


def expanded(pred: dict, gt: dict) -> dict:
    """Marker-only prediction -> per-line coverage, per method.

    expand_method_coverage works on ONE method: it needs that method's predicted
    entries plus the GT executable lines that define the expansion universe. GT
    methods are matched by bare name, the same matching the recalls use.
    """
    gt_by_name = {}
    for sig, ents in gt.items():
        name = sig.split("(")[0].replace(":", ".").split(".")[-1]
        lines = set()
        for e in ents or []:
            if isinstance(e, str):
                try:
                    lines.add(int(e.split("|")[0].strip()))
                except ValueError:
                    pass
        gt_by_name.setdefault(name, set()).update(lines)

    out = {}
    for sig, ents in pred.items():
        name = sig.split("(")[0].replace(":", ".").split(".")[-1]
        glines = gt_by_name.get(name)
        if not glines or not isinstance(ents, list):
            out[sig] = ents
            continue
        try:
            out[sig] = expand_method_coverage(ents, glines)
        except Exception:
            out[sig] = ents
    return out


def mean(xs):
    a = np.asarray([x for x in xs], dtype=float)
    a = a[~np.isnan(a)]
    return float(a.mean()) if a.size else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="Lang")
    ap.add_argument("--arms", default="suspects_sft:SFT+trace,"
                                      "suspects_sft_nost:SFT no-trace,"
                                      "suspects_base:base+trace,"
                                      "suspects_base_nost:base no-trace")
    a = ap.parse_args()

    gt = load_gt(a.project)
    print(f"{a.project}: unmutated ground truth for {len(gt)} bug versions\n")

    print("=" * 92)
    print("COVERAGE QUALITY — suspects sweep (unmutated Lang bugs)")
    print("=" * 92)
    print(f"{'arm':16}{'n':>5}{'meth rec':>10}{'meth prec':>11}{'meth F1':>9}"
          f"{'line rec':>10}{'line exp':>10}{'branch rec':>12}{'no cov':>8}")
    print("-" * 92)

    for spec in a.arms.split(","):
        d, tag = spec.rsplit(":", 1)
        rows = []
        blank = 0
        for f in glob.glob(f"data/trajectories/{d}/*.json"):
            t = json.load(open(f))
            ver = t.get("version") or ""
            g = gt.get(ver)
            if not g:
                continue
            pred = rebuild_coverage(t)
            if not pred:
                blank += 1
                rows.append({"method_recall": 0.0, "method_precision": float("nan"),
                             "method_f1": 0.0, "line_recall": 0.0,
                             "line_expanded": 0.0, "branch_recall": 0.0})
                continue
            sc = run_recalls(g, pred)
            mc = method_confusion(g, pred)
            se = run_recalls(g, expanded(pred, g))
            rows.append({
                "method_recall": sc.get("method_recall", float("nan")),
                "method_precision": mc.get("method_precision", float("nan")),
                "method_f1": mc.get("method_f1", float("nan")),
                "line_recall": sc.get("line_recall", float("nan")),
                "line_expanded": se.get("line_recall", float("nan")),
                "branch_recall": sc.get("branch_recall", float("nan")),
            })
        if not rows:
            continue
        print(f"{tag:16}{len(rows):>5}"
              f"{mean([r['method_recall'] for r in rows]):>10.4f}"
              f"{mean([r['method_precision'] for r in rows]):>11.4f}"
              f"{mean([r['method_f1'] for r in rows]):>9.4f}"
              f"{mean([r['line_recall'] for r in rows]):>10.4f}"
              f"{mean([r['line_expanded'] for r in rows]):>10.4f}"
              f"{mean([r['branch_recall'] for r in rows]):>12.4f}"
              f"{blank:>8}")

    print("-" * 92)
    print("  Macro means over bugs. Runs that emitted no coverage score 0 for")
    print("  recall/F1 and NaN for precision (undefined on an empty prediction),")
    print("  matching analyze_failures' conventions.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

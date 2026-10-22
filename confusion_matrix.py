"""
confusion_matrix.py — per-model line-execution confusion matrix + LaTeX tables,
overall and broken down by covTask marker type (CONDITION / RETURN / BLOCK_END).

The LLM is shown a method's marked lines (covTask block markers, each tagged
CONDITION / RETURN / BLOCK_END) and decides which execute for the given test.
That is a binary classification over the marker set, so the confusion matrix is
defined on exactly that universe:

  Universe L     = covTask markers of a matched method (the lines the LLM judged)
  Positive  (E)  = markers that executed  = L ∩ ground-truth covered lines
  Negative  (N)  = markers that did NOT execute = L \\ E
  Predicted (P)  = LLM-predicted executed lines ∩ L

      TP = |P ∩ E|   FP = |P ∩ N|
      FN = |E \\ P|   TN = |N \\ P|
      Recall = TP / (TP + FN)

Each marker also carries its CFG-role tag, so the same cells are accumulated per
tag — revealing whether models miss CONDITION lines more than RETURN/BLOCK_END.

Why markers and not per-line: ground truth lists only EXECUTED lines (no 0-hit
entries), so a per-line negative set does not exist in the data — markers are the
only universe yielding a meaningful FP/TN. Scope follows analyze_failures.py:
only methods the LLM gave coverage for AND found in GT, whose body resolves.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import covTask
from analyze_failures import (
    RUN_KEY_RE, _find_gt, _gt_index, bare_method_name, gt_line_strs, line_set,
    INITIALIZER_NAMES,
)
from callgraph_tools import _bug_version_from_mutation_id
from cfg_blocks import BlockResolver

TAGS = ("CONDITION", "RETURN", "BLOCK_END")


def _ints(strs):
    out = set()
    for s in strs:
        try:
            out.add(int(s))
        except (ValueError, TypeError):
            pass
    return out


def _new_cells():
    return {"tp": 0, "fp": 0, "fn": 0, "tn": 0}


def _recall(c):
    d = c["tp"] + c["fn"]
    return c["tp"] / d if d else float("nan")


def _precision(c):
    d = c["tp"] + c["fp"]
    return c["tp"] / d if d else float("nan")


def confusion_for_model(model_json: str, resolver: BlockResolver) -> dict:
    data = json.load(open(model_json))
    cells = {"ALL": _new_cells(), **{t: _new_cells() for t in TAGS}}
    excluded_methods = counted_methods = 0

    for entry in data:
        mid = entry.get("mutant_id", "")
        version = _bug_version_from_mutation_id(mid)
        gt_cov = entry.get("method_coverage", {})
        if not gt_cov:
            continue
        by_canon, by_qual = _gt_index(gt_cov)

        for key in entry:
            if not RUN_KEY_RE.match(key):
                continue
            pred_cov = entry[key]
            if not isinstance(pred_cov, dict):
                continue

            matched = {}                      # gt_sig -> set(pred line strs)
            for psig, pentries in pred_cov.items():
                if not isinstance(pentries, list) or bare_method_name(psig) in INITIALIZER_NAMES:
                    continue
                gsig = _find_gt(psig, by_canon, by_qual)
                if gsig is None:
                    continue
                bucket = matched.setdefault(gsig, set())
                for e in pentries:
                    if isinstance(e, str):
                        bucket |= line_set(e)

            for gsig, pred_lines in matched.items():
                tags = resolver.marker_tags(version, gsig, mid)
                if not tags:
                    excluded_methods += 1
                    continue
                counted_methods += 1
                E = _ints(gt_line_strs(gt_cov[gsig]))     # executed markers
                P = _ints(pred_lines)                     # predicted markers
                for line, tag in tags.items():
                    ex, pr = line in E, line in P
                    cell = ("tp" if (ex and pr) else "fn" if ex
                            else "fp" if pr else "tn")
                    cells["ALL"][cell] += 1
                    if tag in cells:
                        cells[tag][cell] += 1

    out = {"counted_methods": counted_methods, "excluded_methods": excluded_methods}
    for k, c in cells.items():
        out[k] = dict(c, recall=_recall(c), precision=_precision(c))
    return out


def pretty_name(stem: str) -> str:
    name = stem.replace("Lang_Method_Coverage_", "")
    for a in ("mistralai-", "RedHatAI-", "neuralmagic-", "google-", "codellama-", "Qwen-"):
        name = name.replace(a, "")
    return name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="data/output/Lang_Method_Coverage_*.json")
    ap.add_argument("--callgraph", default="data/raw/Lang-all_methods.json")
    ap.add_argument("--server", default=covTask.DEFAULT_SERVER)
    ap.add_argument("--out-csv", default="data/output/analysis/confusion_matrix.csv")
    args = ap.parse_args()

    files = sorted(f for f in glob.glob(args.glob) if not f.endswith("_expanded.json"))
    resolver = BlockResolver(args.callgraph, server=args.server)

    rows = []
    for f in files:
        name = pretty_name(Path(f).stem)
        print(f"... {name}")
        r = confusion_for_model(f, resolver)
        r["model"] = name
        rows.append(r)
    rows.sort(key=lambda r: -(r["ALL"]["recall"] if r["ALL"]["recall"] == r["ALL"]["recall"] else -1))

    _write_csv(args.out_csv, rows)
    print("\n% ===== Overall =====\n" + _latex_overall(rows))
    print("\n% ===== Recall by marker type =====\n" + _latex_by_tag(rows))
    print(f"\nCSV (overall + per-tag cells): {args.out_csv}")


def _write_csv(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "scope", "recall", "precision", "tp", "fn", "fp", "tn"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            for scope in ("ALL", *TAGS):
                c = r[scope]
                w.writerow({"model": r["model"], "scope": scope,
                            "recall": round(c["recall"], 4) if c["recall"] == c["recall"] else "",
                            "precision": round(c["precision"], 4) if c["precision"] == c["precision"] else "",
                            "tp": c["tp"], "fn": c["fn"], "fp": c["fp"], "tn": c["tn"]})


def _fmt(x):
    return "--" if x != x else f"{x:.3f}"


def _latex_overall(rows) -> str:
    body = "\n".join(
        f"{r['model'].replace('_', chr(92)+'_')} & {_fmt(r['ALL']['recall'])} & "
        f"{r['ALL']['tp']} & {r['ALL']['fn']} & {r['ALL']['fp']} & {r['ALL']['tn']} \\\\"
        for r in rows
    )
    return "\n".join([
        r"\begin{table}[t]\centering",
        r"\caption{Line-execution prediction over covTask markers (Lang, all "
        r"mutants/runs). Positive = marker executed; negative = executable marker "
        r"that did not execute.}",
        r"\label{tab:confusion}",
        r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"Model & Recall & TP & FN & FP & TN \\", r"\midrule",
        body, r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])


def _latex_by_tag(rows) -> str:
    body = "\n".join(
        f"{r['model'].replace('_', chr(92)+'_')} & "
        f"{_fmt(r['CONDITION']['recall'])} & {_fmt(r['RETURN']['recall'])} & "
        f"{_fmt(r['BLOCK_END']['recall'])} & {_fmt(r['ALL']['recall'])} \\\\"
        for r in rows
    )
    return "\n".join([
        r"\begin{table}[t]\centering",
        r"\caption{Execution-prediction recall by covTask marker type.}",
        r"\label{tab:confusion-bytag}",
        r"\begin{tabular}{lrrrr}", r"\toprule",
        r"Model & Condition & Return & Block-end & Overall \\", r"\midrule",
        body, r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])


if __name__ == "__main__":
    main()

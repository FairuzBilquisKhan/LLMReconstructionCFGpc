"""
eval_expansion.py — score an LLM coverage prediction file against ground
truth, both raw and after block-expansion. Reports precision, recall, and F1
at the line level so the recall lift from expansion is visible directly.

Usage
-----
    python eval_expansion.py <ground_truth.json> <prediction.json>
    python eval_expansion.py <ground_truth.json> <prediction.json> --methods

Both JSON files use the same shape:
    [
        {
            "mutant_id": "Lang-50_273|270",
            "method_coverage": {
                "<fqcn:method(...)>": ["<line>|<hits>[|...]", ...],
                ...
            }
        },
        ...
    ]

Output: a small table of micro-averaged P/R/F1 over all (mutant, method, line)
triples, raw vs. expanded, with the recall delta highlighted.

This evaluator does NOT compare hit counts exactly; it compares the *set* of
lines reported as executed. Hit-count accuracy is a separate dimension that
should be added once the line-set numbers are stable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from expand_coverage import expand_method_coverage, parse_entry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def lines_in(entries: List[str]) -> set:
    """Return the set of line numbers from a list of coverage entries."""
    return {parse_entry(e)[0] for e in entries}


def index_by_mutant(records: List[dict]) -> Dict[str, Dict[str, List[str]]]:
    """Build {mutant_id: method_coverage_dict} from the JSON list-of-records
    shape."""
    out: Dict[str, Dict[str, List[str]]] = {}
    for rec in records:
        mid = rec.get("mutant_id")
        cov = rec.get("method_coverage", {}) or {}
        if mid is not None:
            out[mid] = cov
    return out


def micro_prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


# ---------------------------------------------------------------------------
# Main scoring loop
# ---------------------------------------------------------------------------

def score(
    gt_by_mutant: Dict[str, Dict[str, List[str]]],
    pred_by_mutant: Dict[str, Dict[str, List[str]]],
    per_method: bool = False,
) -> None:
    tp_raw = fp_raw = fn_raw = 0
    tp_exp = fp_exp = fn_exp = 0
    n_mutants_scored = 0
    n_methods_scored = 0
    n_mutants_skipped = 0

    for mutant_id, pred_cov in pred_by_mutant.items():
        gt_cov = gt_by_mutant.get(mutant_id)
        if gt_cov is None:
            n_mutants_skipped += 1
            continue
        n_mutants_scored += 1

        for method, pred_entries in pred_cov.items():
            gt_entries = gt_cov.get(method, [])
            gt_set = lines_in(gt_entries)
            if not gt_set:
                # Method has no ground-truth executable lines — nothing to score.
                continue
            n_methods_scored += 1

            raw_set = lines_in(pred_entries)
            exp_entries = expand_method_coverage(
                pred_entries,
                [parse_entry(e)[0] for e in gt_entries],
            )
            exp_set = lines_in(exp_entries)

            tp_raw += len(raw_set & gt_set)
            fp_raw += len(raw_set - gt_set)
            fn_raw += len(gt_set - raw_set)

            tp_exp += len(exp_set & gt_set)
            fp_exp += len(exp_set - gt_set)
            fn_exp += len(gt_set - exp_set)

            if per_method:
                p_r, r_r, f1_r = micro_prf(
                    len(raw_set & gt_set),
                    len(raw_set - gt_set),
                    len(gt_set - raw_set),
                )
                p_e, r_e, f1_e = micro_prf(
                    len(exp_set & gt_set),
                    len(exp_set - gt_set),
                    len(gt_set - exp_set),
                )
                method_short = method if len(method) <= 70 else method[:67] + "..."
                print(
                    f"  {mutant_id:30s} {method_short:70s} "
                    f"raw R={r_r:.2f} F1={f1_r:.2f} | "
                    f"exp R={r_e:.2f} F1={f1_e:.2f}"
                )

    # Aggregate report.
    p_r, r_r, f1_r = micro_prf(tp_raw, fp_raw, fn_raw)
    p_e, r_e, f1_e = micro_prf(tp_exp, fp_exp, fn_exp)

    print()
    print(f"Mutants scored:  {n_mutants_scored}")
    print(f"Mutants skipped: {n_mutants_skipped} (no ground truth)")
    print(f"Methods scored:  {n_methods_scored}")
    print()
    print(f"{'':12s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s}")
    print(f"{'raw':12s} {p_r:>10.4f} {r_r:>10.4f} {f1_r:>10.4f}")
    print(f"{'expanded':12s} {p_e:>10.4f} {r_e:>10.4f} {f1_e:>10.4f}")
    print(
        f"{'delta':12s} {p_e - p_r:>+10.4f} {r_e - r_r:>+10.4f} "
        f"{f1_e - f1_r:>+10.4f}"
    )

    if r_e == r_r:
        print()
        print(
            "Note: raw recall == expanded recall. This usually means the "
            "prediction file already lists every executable line per method "
            "(not just CFG basic-block markers), so expansion is a no-op. "
            "After the prompt change to emit marker-only coverage, the "
            "delta should become positive."
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ground_truth", type=Path, help="Ground-truth coverage JSON.")
    ap.add_argument("prediction",   type=Path, help="LLM prediction coverage JSON.")
    ap.add_argument(
        "--methods",
        action="store_true",
        help="Print per-method scores in addition to the aggregate.",
    )
    args = ap.parse_args()

    try:
        gt_records = json.loads(args.ground_truth.read_text())
        pred_records = json.loads(args.prediction.read_text())
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON: {e}", file=sys.stderr)
        return 2

    gt_by_mutant = index_by_mutant(gt_records)
    pred_by_mutant = index_by_mutant(pred_records)

    if not pred_by_mutant:
        print("No mutants in prediction file.", file=sys.stderr)
        return 1
    if not gt_by_mutant:
        print("No mutants in ground-truth file.", file=sys.stderr)
        return 1

    print(f"Ground truth: {args.ground_truth.name}  ({len(gt_by_mutant)} mutants)")
    print(f"Prediction:   {args.prediction.name}    ({len(pred_by_mutant)} mutants)")
    print()

    score(gt_by_mutant, pred_by_mutant, per_method=args.methods)
    return 0


if __name__ == "__main__":
    sys.exit(main())

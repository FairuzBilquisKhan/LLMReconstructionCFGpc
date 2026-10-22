"""
expand_coverage.py — expand marker-only LLM coverage predictions to per-line
coverage by inheriting each marker's hit count to the unmarked code lines that
belong to the same basic block.

Semantics
---------
The LLM emits one entry per executed *marker* line:
    "<line>|<hits>"                                  (non-branching marker)
    "<line>|<hits>|<branches_cov/total>|<cond_id:cov/total,...>"  (branching marker)

A marker is the last statement of a basic block (CONDITION / RETURN /
block-end). Every code line in the same basic block has — by definition of a
basic block — the same execution count as the marker. So for each predicted
marker M at source line L_M with hits H_M:

    All known-executable lines G strictly between the previous marker (or the
    method's first line) and L_M inherit H_M (with no branch info — interior
    lines have no conditional expression).

The "known-executable" line set comes from the ground-truth Cobertura output
for the method, which lists every executable line the coverage tool tracks.
Using ground truth as the executable-line universe means we don't need to
parse source or rerun tree-climber to expand.

This is the recall-uncapping move agreed with the user: the LLM never has to
predict trivial straight-line statements; the evaluator derives them
deterministically from block membership.
"""

from __future__ import annotations

import bisect
import json
import re
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple


def parse_entry(entry: str) -> Tuple[int, int, Optional[str]]:
    """Parse 'line|hits[|...]' into (line, hits, branch_info_str_or_None).

    Examples:
        '110|1'                -> (110, 1, None)
        '539|2|(1/2)|(0:1/2)'  -> (539, 2, '(1/2)|(0:1/2)')
    """
    parts = entry.split("|", 2)
    if len(parts) < 2:
        raise ValueError(f"Malformed coverage entry: {entry!r}")
    line = int(parts[0])
    hits = int(parts[1])
    rest = parts[2] if len(parts) >= 3 and parts[2] else None
    return line, hits, rest


def format_entry(line: int, hits: int, rest: Optional[str]) -> str:
    """Inverse of parse_entry. Interior lines (no branches) get the short form."""
    return f"{line}|{hits}|{rest}" if rest else f"{line}|{hits}"


def parse_entries_skip_malformed(
    entries: Iterable[str],
) -> List[Tuple[int, int, Optional[str]]]:
    """Parse entries, dropping any that aren't 'line|hits[|...]'.

    LLM predictions sometimes contain noise — a literal 'N/A', or a 'LINE|HITS'
    header echoed from the prompt — that carries no coverage. Those are skipped
    so a few hallucinated tokens don't sink a whole run.
    """
    out: List[Tuple[int, int, Optional[str]]] = []
    for e in entries:
        try:
            out.append(parse_entry(e))
        except (ValueError, AttributeError):
            continue
    return out


def expand_method_coverage(
    predicted: List[str],
    gt_lines: Iterable[int],
    true_markers: Optional[Iterable[int]] = None,
) -> List[str]:
    """Expand a single method's marker-only prediction to per-line.

    Args:
        predicted: the LLM's '<line>|<hits>[|...]' entries for this method.
        gt_lines:  the executable-line numbers (ints) from ground truth for
                   this method. These define the universe of expansion targets.
        true_markers: optional set of the method's real basic-block-end lines
                   (precomputed via tree-climber, see cfg_blocks.BlockResolver).
                   When supplied, block boundaries come from these markers
                   instead of being inferred from the predictions, which fixes
                   the 0-hit-skip limitation described below.

    Returns:
        Sorted list of entries: every predicted marker is preserved verbatim,
        plus every ground-truth line strictly between consecutive predicted
        markers inherits the *later* marker's hit count (block-end semantics).

    Limitation (only when `true_markers` is None):
        If the LLM omits a marker that had 0 hits, the previous predicted
        marker's range will incorrectly absorb the skipped marker's interior
        lines. Passing `true_markers` removes this failure mode: a skipped
        block end is still a boundary, so the previous block cannot reach past
        it, and interior lines of an un-predicted block stay un-predicted.
    """
    if not predicted:
        return []

    parsed = sorted(parse_entries_skip_malformed(predicted), key=lambda t: t[0])
    gt_sorted = sorted(set(gt_lines))

    if true_markers is not None:
        return _expand_with_true_markers(parsed, gt_sorted, true_markers)

    merged = _merge_predicted(parsed)               # line -> (hits, rest)
    out: Dict[int, Tuple[int, Optional[str]]] = dict(merged)
    prev_marker_line = -1  # so the first marker owns (-inf, L_0]

    g_idx = 0
    for line in sorted(merged):
        hits = merged[line][0]
        # Interior GT lines in (prev_marker_line, line) inherit `hits` with
        # no branch info. Advance the GT cursor monotonically.
        while g_idx < len(gt_sorted) and gt_sorted[g_idx] <= prev_marker_line:
            g_idx += 1
        j = g_idx
        while j < len(gt_sorted) and gt_sorted[j] < line:
            g = gt_sorted[j]
            if g not in out:
                out[g] = (hits, None)
            j += 1
        prev_marker_line = line

    return [format_entry(ln, h, r) for ln, (h, r) in sorted(out.items())]


def _merge_predicted(
    parsed: List[Tuple[int, int, Optional[str]]],
) -> Dict[int, Tuple[int, Optional[str]]]:
    """Collapse parsed entries to line -> (hits, rest).

    If a line is predicted more than once, keep the branch info from whichever
    entry carried it and the maximum hit count — so a duplicate bare 'line|hits'
    never erases a sibling 'line|hits|branches' (which would drop a predicted
    branch and inflate the branch-miss count downstream)."""
    merged: Dict[int, Tuple[int, Optional[str]]] = {}
    for line, hits, rest in parsed:
        if line in merged:
            prev_hits, prev_rest = merged[line]
            hits = max(hits, prev_hits)
            rest = rest or prev_rest
        merged[line] = (hits, rest)
    return merged


def _expand_with_true_markers(
    parsed: List[Tuple[int, int, Optional[str]]],
    gt_sorted: List[int],
    true_markers: Iterable[int],
) -> List[str]:
    """Block-boundary expansion using known true markers.

    Each GT line belongs to the block whose representative (block end) is the
    smallest boundary >= it. It inherits that block's hits ONLY if that marker
    was predicted (i.e. the LLM judged the block executed). Predicted markers
    are preserved verbatim, including their branch info.
    """
    pred = _merge_predicted(parsed)
    out: Dict[int, Tuple[int, Optional[str]]] = dict(pred)
    boundaries = sorted(set(true_markers) | set(pred))
    for g in gt_sorted:
        if g in out:
            continue
        i = bisect.bisect_left(boundaries, g)
        if i == len(boundaries):
            continue                      # no block end at or after this line
        marker = boundaries[i]
        if marker in pred:                # block predicted as executed
            out[g] = (pred[marker][0], None)
    return [format_entry(ln, h, r) for ln, (h, r) in sorted(out.items())]


def expand_run(
    predicted_run: Dict[str, List[str]],
    gt_run: Dict[str, List[str]],
    marker_fn: Optional[Callable[[str], Optional[Set[int]]]] = None,
) -> Dict[str, List[str]]:
    """Expand every method in one mutant's predicted coverage.

    Methods present in `predicted_run` but absent from `gt_run` are returned
    unchanged (no GT line universe to expand into). Methods present in
    `gt_run` but absent from `predicted_run` are not added; that's a true
    miss, not something expansion can fix.

    If `marker_fn` is given, it maps a method signature -> its true marker set
    (or None when unavailable); markers are then used for boundary-accurate
    expansion. When it returns None, expansion falls back to prediction-only
    boundaries for that method.
    """
    out: Dict[str, List[str]] = {}
    for method, pred_entries in predicted_run.items():
        gt_entries = gt_run.get(method, [])
        gt_line_ints = [t[0] for t in parse_entries_skip_malformed(gt_entries)]
        markers = marker_fn(method) if marker_fn is not None else None
        out[method] = expand_method_coverage(
            pred_entries, gt_line_ints, true_markers=markers
        )
    return out


# ---------------------------------------------------------------------------
# File-level driver
# ---------------------------------------------------------------------------

_RUN_KEY_RE = re.compile(r"^(?P<model>.+)_run_(?P<run>\d+)_method_coverage$")
_GT_KEY = "method_coverage"


def expand_json_file(
    in_path: str,
    out_path: Optional[str] = None,
    marker_fn_factory: Optional[Callable[[dict], Callable[[str], Optional[Set[int]]]]] = None,
) -> str:
    """Expand every '<model>_run_<i>_method_coverage' block in a results JSON.

    Reads the list-of-mutants JSON, expands each run's predictions against the
    mutant's ground-truth `method_coverage`, and writes a new file (default:
    '<stem>_expanded.json') with the run-coverage keys replaced by their
    expanded form. All other keys are preserved verbatim.

    `marker_fn_factory`, if given, receives the mutant entry and returns a
    per-method marker_fn for boundary-accurate expansion (used by
    analyze_failures.py to inject a tree-climber resolver). Omit it for plain
    prediction-boundary expansion with no external dependency.
    """
    in_path = str(in_path)
    data = json.load(open(in_path))
    if not isinstance(data, list):
        raise ValueError(f"Expected a top-level JSON list in {in_path}")

    for entry in data:
        gt_run = entry.get(_GT_KEY, {})
        marker_fn = marker_fn_factory(entry) if marker_fn_factory else None
        for key in list(entry.keys()):
            if _RUN_KEY_RE.match(key):
                entry[key] = expand_run(entry[key], gt_run, marker_fn=marker_fn)

    if out_path is None:
        p = Path(in_path)
        out_path = str(p.with_name(p.stem + "_expanded" + p.suffix))
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    return out_path


# ---------------------------------------------------------------------------
# Self-test — `python expand_coverage.py` runs these.
# ---------------------------------------------------------------------------

def _selftest() -> None:
    # validate example from the prompt: markers at lines 11, 12, 14.
    # LLM predicts 11 (hit 1, branching: 2/4 covered, cond0=1/2, cond1=1/2)
    # and 12 (hit 1). Line 14 omitted (skipped).
    # GT executable lines: 10, 11, 12, 14 (lines 13, 15 are braces).
    predicted = ["11|1|(2/4)|(0:1/2,1:1/2)", "12|1"]
    gt_lines = [10, 11, 12, 14]
    expanded = expand_method_coverage(predicted, gt_lines)
    # Expected: 10 inherits 11's hit count (1); 11 preserved; 12 preserved.
    # 14 NOT touched (predicted didn't reach it; it's outside any predicted
    # block's range).
    assert expanded == [
        "10|1",
        "11|1|(2/4)|(0:1/2,1:1/2)",
        "12|1",
    ], f"validate expansion wrong: {expanded}"

    # reciprocals: markers at 21, 22, 25. LLM predicts 21, 25 (22 skipped).
    # GT executable lines: 20, 21, 22, 24, 25.
    predicted = ["21|1|(1/2)|(0:1/2)", "25|1"]
    gt_lines = [20, 21, 22, 24, 25]
    expanded = expand_method_coverage(predicted, gt_lines)
    # 20 inherits 21's hits (1); 21 preserved; 22 inherits 25's hits (1)
    # WRONGLY — this is the limitation noted above (skipped marker 22 lets
    # block ending at 25 absorb line 22). 24 inherits 25's hits (1); 25
    # preserved.
    assert expanded == [
        "20|1",
        "21|1|(1/2)|(0:1/2)",
        "22|1",  # known limitation: should be 0
        "24|1",
        "25|1",
    ], f"reciprocals expansion wrong: {expanded}"

    # Empty prediction → empty output (no markers, nothing to expand).
    assert expand_method_coverage([], [1, 2, 3]) == []

    # No GT lines → only markers preserved.
    assert expand_method_coverage(["10|3"], []) == ["10|3"]

    print("expand_coverage.py self-tests passed.")


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 2 and sys.argv[1] == "expand":
        if len(sys.argv) < 3:
            print("usage: python expand_coverage.py expand <results.json> [out.json]")
            sys.exit(2)
        out = expand_json_file(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
        print(f"Wrote expanded coverage: {out}")
    else:
        _selftest()

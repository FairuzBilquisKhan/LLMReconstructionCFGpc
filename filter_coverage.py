"""
filter_coverage.py — clean an unmutated coverage JSON for use as ground truth.

Input format (e.g. data/raw/Lang_unmutated_method_coverage.json):
    {
      "metadata": {...},
      "bugs": {
        "<n>_buggy_coverage": {
          "metadata": {...}, "coverage": {...}, "coverage_output": "...",
          "method_coverage": { "<method>": ["<line>|<hits>[|...]", ...], ... }
        }, ...
      }
    }

Filtering (method_coverage only; everything else is left untouched):
  - drop zero-hit lines  — entries whose hit count (the 2nd '|' field) is 0.
  - drop empty methods   — methods with no entries left (already empty, or
                           emptied by the zero-hit removal).

An entry whose hit count can't be parsed is KEPT (conservative — we only remove
what we can positively identify as zero-hit). Writes '<input>_filtered.json'.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def hits_of(entry: str) -> Optional[int]:
    """Hit count from a '<line>|<hits>[|...]' entry, or None if unparseable."""
    parts = entry.split("|")
    if len(parts) >= 2:
        v = parts[1].strip()
        if v.lstrip("-").isdigit():
            return int(v)
    return None


def filter_method_coverage(mc: Dict[str, list]) -> Tuple[Dict[str, list], int, int]:
    """Return (filtered, zero_hit_removed, methods_removed)."""
    out: Dict[str, list] = {}
    zero_removed = 0
    methods_removed = 0
    for method, entries in mc.items():
        if not isinstance(entries, list):
            out[method] = entries
            continue
        kept: List = []
        for e in entries:
            if isinstance(e, str) and hits_of(e) == 0:
                zero_removed += 1
            else:
                kept.append(e)
        if kept:
            out[method] = kept
        else:
            methods_removed += 1
    return out, zero_removed, methods_removed


def filter_file(in_path: str, out_path: Optional[str] = None) -> str:
    data = json.load(open(in_path))
    bugs = data.get("bugs", {})
    if not isinstance(bugs, dict):
        raise ValueError(f"{in_path}: expected a top-level 'bugs' object")

    tot_zero = tot_methods_removed = before = after = 0
    for bug in bugs.values():
        if not isinstance(bug, dict):
            continue
        mc = bug.get("method_coverage")
        if not isinstance(mc, dict):
            continue
        before += len(mc)
        filtered, zero, removed = filter_method_coverage(mc)
        bug["method_coverage"] = filtered
        tot_zero += zero
        tot_methods_removed += removed
        after += len(filtered)

    if out_path is None:
        p = Path(in_path)
        out_path = str(p.with_name(p.stem + "_filtered" + p.suffix))
    json.dump(data, open(out_path, "w"), indent=2)

    print(f"bugs:                 {len(bugs)}")
    print(f"zero-hit lines removed: {tot_zero}")
    print(f"empty methods removed:  {tot_methods_removed}")
    print(f"methods: {before} -> {after}")
    print(f"written: {out_path}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("-o", "--output", default=None)
    args = ap.parse_args()
    filter_file(args.input, args.output)


if __name__ == "__main__":
    main()

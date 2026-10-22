"""
clean_coverage.py — filter + convert any coverage JSON in one pass.

Recursively finds every "method_coverage" dict (whether it sits at bug level,
as in the Lang file, or nested inside a bug's "mutants" list, as in the Math
file) and, for each:
  - drops zero-hit lines and methods left empty   (filter_coverage logic),
  - rewrites method keys 'Class.method(desc)Ret' -> 'Class:method(params)'
                                                    (convert_unmutated_names).

Project-agnostic: pass the input path. Dry-run by default (prints stats +
samples); --apply writes '<input>_filtered.json'.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile

from convert_unmutated_names import convert_name
from filter_coverage import filter_method_coverage


def clean_method_coverage(mc: dict):
    """Filter then convert one method_coverage dict.
    Returns (cleaned, zero_removed, methods_removed, fails, samples)."""
    filtered, zero, removed = filter_method_coverage(mc)
    cleaned, fails, samples = {}, [], []
    for k, v in filtered.items():
        try:
            nk = convert_name(k)
        except Exception as e:  # keep original key, record the failure
            nk, _ = k, fails.append((k, str(e)))
        if nk != k and "(" in k and k[k.index("(") + 1] != ")" and len(samples) < 1:
            samples.append((k, nk))
        cleaned[nk] = v
    return cleaned, zero, removed, fails, samples


def walk(obj, stats, samples, fails):
    """Transform every nested method_coverage dict in place."""
    if isinstance(obj, dict):
        for key in list(obj.keys()):
            val = obj[key]
            if key == "method_coverage" and isinstance(val, dict):
                stats["mc_dicts"] += 1
                stats["methods_before"] += len(val)
                cleaned, zero, removed, f, s = clean_method_coverage(val)
                obj[key] = cleaned
                stats["zero"] += zero
                stats["methods_removed"] += removed
                stats["methods_after"] += len(cleaned)
                fails.extend(f)
                if len(samples) < 12:
                    samples.extend(s)
            else:
                walk(val, stats, samples, fails)
    elif isinstance(obj, list):
        for item in obj:
            walk(item, stats, samples, fails)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="coverage JSON to clean")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--apply", action="store_true", help="write the result")
    args = ap.parse_args()

    data = json.load(open(args.input))
    stats = {"mc_dicts": 0, "zero": 0, "methods_removed": 0,
             "methods_before": 0, "methods_after": 0}
    samples, fails = [], []
    walk(data, stats, samples, fails)

    print(f"method_coverage dicts: {stats['mc_dicts']}")
    print(f"zero-hit lines removed: {stats['zero']}")
    print(f"empty methods removed:  {stats['methods_removed']}")
    print(f"methods: {stats['methods_before']} -> {stats['methods_after']}")
    print(f"name conversions failed: {len(fails)}")
    print("--- sample conversions ---")
    for a, b in samples[:12]:
        print(f"  {a}\n   -> {b}")
    if fails:
        print("--- FAILURES (kept as-is) ---")
        for k, e in fails[:20]:
            print(f"  {k}  ({e})")

    if not args.apply:
        print("\n(dry run — pass --apply to write)")
        return
    if fails:
        print("\n⚠ refusing to --apply with conversion failures.")
        raise SystemExit(1)

    out = args.output or (os.path.splitext(args.input)[0] + "_filtered.json")
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(out) or ".", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, out)
    print(f"\n✓ wrote {out}")


if __name__ == "__main__":
    main()

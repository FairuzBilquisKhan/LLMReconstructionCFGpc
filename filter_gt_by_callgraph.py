"""
filter_gt_by_callgraph.py — drop ground-truth coverage for methods not present
in the callgraph (e.g. Math-all_methods.json).

method_recall counts every GT method in the denominator, but some GT methods are
not in the callgraph at all, so the LLM can never fetch them via
get_method_definition. They unfairly depress recall. A GT method is REMOVED iff
its `Class:method` name (parameters ignored) is absent from EVERY signature in
that mutant's version of the callgraph. This catches:
  - inner classes        Foo$Bar:m(...)        (no inner-class bodies indexed)
  - static initializers  Foo:<clinit>()        (not indexed)
  - genuinely-absent names

It deliberately KEEPS a method whose name IS present but whose parameter list
merely differs in format (an overload match) — that is not an "absent" method.

Default is a DRY RUN with a reason breakdown. Pass --apply to write the filtered
JSONs in place (.pre_gtfilter.bak backup, not overwritten if it already exists).

  python filter_gt_by_callgraph.py                       # dry run, Math
  python filter_gt_by_callgraph.py --apply               # write + backups
  python filter_gt_by_callgraph.py --callgraph data/raw/Lang-all_methods.json \
      --model-json data/output/Lang_Method_Coverage_gpt-4o-mini.json --apply
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, Set

from cfg_blocks import BlockResolver
from callgraph_tools import _canonical_sig
from analyze_failures import entry_version, MODELS

DEFAULT_CALLGRAPH = "data/raw/Math-all_methods.json"
DEFAULT_MODEL_JSONS = [
    f"data/output/Math_Method_Coverage_{m}.json" for m in MODELS
]
GT_KEY = "method_coverage"
UNMUT_SUFFIX = "_unmutated_method_coverage"


def _head(sig: str) -> str:
    """'Class:method' lowercased, parameters stripped — same form used by the
    resolver's name-only index."""
    return _canonical_sig(sig).split("(", 1)[0].strip().lower()


def _tail_head(sig_head: str) -> str:
    """Drop the first 4 dotted package segments of the class, mirroring
    get_method_definition's tail-match (handles `cli` vs `cli2`-style prefix
    differences between GT and callgraph). Operates on an already-lowered head."""
    cls, sep, m = sig_head.partition(":")
    segs = cls.split(".")
    if len(segs) <= 4:
        return sig_head
    tail = ".".join(segs[4:])
    return f"{tail}:{m}" if sep else tail


class NamePresence:
    """Per-version sets of full + tail method-name heads in the callgraph."""

    def __init__(self, resolver: BlockResolver):
        self.resolver = resolver
        self._cache: Dict[str, tuple] = {}

    def _sets(self, version: str):
        if version not in self._cache:
            full = {
                k.split("(", 1)[0].strip().lower()
                for k in self.resolver._version_bodies(version)
            }
            tail = {_tail_head(h) for h in full}
            self._cache[version] = (full, tail)
        return self._cache[version]

    def present(self, version: str, sig: str) -> bool:
        full, tail = self._sets(version)
        h = _head(sig)
        return h in full or _tail_head(h) in tail


def _reason(sig: str) -> str:
    s = sig.lower()
    if "$" in sig:
        return "inner_class($)"
    if "<clinit>" in s:
        return "<clinit>"
    if "<init>" in s:
        return "<init>"
    return "name_absent"


def gt_keys_for_entry(entry: dict, include_unmutated: bool):
    if GT_KEY in entry and isinstance(entry[GT_KEY], dict):
        yield GT_KEY, entry_version(entry.get("mutant_id", ""))
    if include_unmutated:
        mid = entry.get("mutant_id", "")
        k = f"{mid}{UNMUT_SUFFIX}"
        if k in entry and isinstance(entry[k], dict):
            yield k, entry_version(mid)


def process_file(np: NamePresence, path: str, include_unmutated: bool,
                 apply: bool) -> dict:
    data = json.load(open(path))
    total = removed = 0
    reasons: Counter = Counter()
    samples: list = []
    for entry in data:
        for gt_key, version in gt_keys_for_entry(entry, include_unmutated):
            gt = entry[gt_key]
            for sig in list(gt.keys()):
                total += 1
                if "<init>" in sig.lower():
                    continue  # never remove constructors (user directive)
                # Remove only methods absent from the callgraph (after package-
                # tail matching). Inner classes ($) present in the callgraph are
                # KEPT; only the genuinely-absent ones are removed.
                if not np.present(version, sig):
                    removed += 1
                    reasons[_reason(sig)] += 1
                    if len(samples) < 30:
                        samples.append((_reason(sig), version, sig))
                    if apply:
                        del gt[sig]

    if apply and removed:
        bak = path + ".pre_gtfilter.bak"
        if not Path(bak).exists():
            shutil.copy2(path, bak)
        json.dump(data, open(path, "w"), indent=2)

    return {"path": path, "total": total, "removed": removed,
            "reasons": reasons, "samples": samples}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--callgraph", default=DEFAULT_CALLGRAPH)
    ap.add_argument("--model-json", action="append", default=None,
                    help="repeatable; defaults to the 5 Math model JSONs")
    ap.add_argument("--include-unmutated", action="store_true")
    ap.add_argument("--apply", action="store_true",
                    help="write filtered JSONs in place (.pre_gtfilter.bak backup)")
    args = ap.parse_args()

    model_jsons = args.model_json or DEFAULT_MODEL_JSONS
    print(f"Loading callgraph: {args.callgraph}")
    np = NamePresence(BlockResolver(args.callgraph))
    mode = "APPLY (writing changes)" if args.apply else "DRY RUN (no changes)"
    print(f"Mode: {mode}  | rule: remove GT methods whose Class:method name is "
          f"absent from the callgraph\n")

    grand_total = grand_removed = 0
    agg: Counter = Counter()
    shown_samples = False
    for mj in model_jsons:
        if not Path(mj).exists():
            print(f"  SKIP (missing): {mj}")
            continue
        r = process_file(np, mj, args.include_unmutated, args.apply)
        grand_total += r["total"]
        grand_removed += r["removed"]
        agg.update(r["reasons"])
        pct = 100 * r["removed"] / r["total"] if r["total"] else 0
        print(f"{Path(mj).name}")
        print(f"  GT methods: {r['total']}  | remove: {r['removed']} ({pct:.1f}%)  "
              f"| {dict(r['reasons'])}")
        if not shown_samples:
            for reason, ver, sig in r["samples"][:8]:
                print(f"      [{reason}] {ver}  {sig}")
            shown_samples = True
        print()

    pct = 100 * grand_removed / grand_total if grand_total else 0
    print("=" * 70)
    print(f"TOTAL GT methods: {grand_total}  | "
          f"{'removed' if args.apply else 'would remove'}: {grand_removed} ({pct:.1f}%)")
    print(f"reasons: {dict(agg)}")
    if not args.apply:
        print("\nDRY RUN — nothing written. Re-run with --apply to filter.")


if __name__ == "__main__":
    main()

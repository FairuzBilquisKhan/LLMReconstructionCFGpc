#!/usr/bin/env python3
"""add_mutations.py — attach mutation records to <Project>-all_methods_new.json.

The old enrichment (method_bodies.enrich_json_files) never ran: MUTATION_JSON_PATH
was a str with .exists()/.glob() called on it, and it pointed at a single file
while being globbed as a directory. Only 403 of 112,465 old Lang entries ended up
with a `mutation` field.

JOIN KEY: (target_file, line) -> the method whose line range contains that line.
NOT the method signature. Mutation tools emit signatures in their own dialect
(`org.foo.Bar@method(args)`), and the rebuilt file uses the parser's dialect
(`org.foo.Bar$Inner:method(args)`); matching those is guesswork. Line containment
is exact and format-independent.

Nested ranges: a method body can contain an anonymous class whose methods have
their own ranges, so a line may sit inside several. The SMALLEST containing range
wins -- that is the method the mutated statement actually belongs to.

Output format matches what callgraph_tools._parse_mutation_entry already reads:
    "mutation": ["<mutant_id>:<line>:<before> |==> <after>", ...]

Usage:
    python add_mutations.py --project Lang
    python add_mutations.py --project Lang --dry-run
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parent / "data" / "raw"


def file_for(fqcn: str) -> str:
    """org.foo.Outer$Inner -> org/foo/Outer.java (nested classes share a file)."""
    return fqcn.split("$", 1)[0].replace(".", "/") + ".java"


def line_span(entry: dict) -> tuple[int, int] | None:
    m = re.match(r"\s*(\d+)\s*-\s*(\d+)", str(entry.get("lines") or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def attach_mutations(data: dict, info_path) -> collections.Counter:
    """Attach `mutation` records to an in-memory methods dict, in place.

    data:      {version: [{method, lines, body, ...}]}
    info_path: <Project>_mutation_info.json

    Returns a Counter with mutations_total / attached / file_not_found /
    line_outside_any_method / version_absent / entries_touched.
    """
    info = json.load(open(info_path))

    # (version, source file) -> [(start, end, entry)]
    index: dict = collections.defaultdict(list)
    for version, entries in data.items():
        for e in entries:
            span = line_span(e)
            if not span:
                continue
            cls = e["method"].split(":", 1)[0]
            index[(version, file_for(cls))].append((span[0], span[1], e))

    stats = collections.Counter()
    attached: dict = collections.defaultdict(list)

    for bug in info:
        for mutant in bug.get("mutants", []):
            mid = mutant.get("mutant_id", "")
            version = mid.split("_", 1)[0]
            if version not in data:
                stats["version_absent"] += 1
                continue
            for mu in mutant.get("mutations", []):
                stats["mutations_total"] += 1
                try:
                    line = int(mu["line"])
                except (KeyError, TypeError, ValueError):
                    stats["bad_line"] += 1
                    continue
                tf = (mu.get("target_file") or "").replace("\\", "/")
                # mutation tools report a nested class as its own file
                # (FastDateFormat$PaddedNumberField.java); the source file is the
                # outer class, which is how the methods file indexes it. Without
                # this, attachment drops from 97.3% to 84.6%.
                tf = re.sub(r"\$[^/]*\.java$", ".java", tf)

                buckets = [k for k in index
                           if k[0] == version and (k[1].endswith(tf) or tf.endswith(k[1]))]
                if not buckets:
                    stats["file_not_found"] += 1
                    continue

                # smallest containing range wins: a method holding an anonymous
                # class contains that class's methods, and the inner one owns
                # the statement
                best = None
                for key in buckets:
                    for start, end, entry in index[key]:
                        if start <= line <= end and (best is None or end - start < best[0]):
                            best = (end - start, entry)
                if best is None:
                    stats["line_outside_any_method"] += 1
                    continue

                stats["attached"] += 1
                attached[id(best[1])].append(
                    f"{mid}:{line}:{mu.get('before','')} |==> {mu.get('after','')}")

    for entries in data.values():
        for e in entries:
            recs = attached.get(id(e))
            if recs:
                e["mutation"] = recs
                stats["entries_touched"] += 1
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--methods", default="")
    ap.add_argument("--mutations", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    mpath = Path(a.methods) if a.methods else RAW / f"{a.project}-all_methods_new.json"
    xpath = Path(a.mutations) if a.mutations else RAW / f"{a.project}_mutation_info.json"
    for p in (mpath, xpath):
        if not p.exists():
            print(f"missing: {p}", file=sys.stderr)
            return 1

    data = json.load(open(mpath))
    stats = attach_mutations(data, xpath)

    tot = stats["mutations_total"] or 1
    print(f"mutations in {xpath.name:32} {stats['mutations_total']}")
    print(f"  attached to a method                  {stats['attached']:6}"
          f"  ({100*stats['attached']/tot:.1f}%)")
    print(f"  target file not in the methods file   {stats['file_not_found']:6}")
    print(f"  line outside every method range       {stats['line_outside_any_method']:6}")
    print(f"  mutant's version not rebuilt          {stats['version_absent']:6}")
    print(f"\nmethod entries carrying a mutation      {stats['entries_touched']}")

    if a.dry_run:
        print("\n--dry-run: nothing written")
        return 0
    json.dump(data, open(mpath, "w"), indent=1)
    print(f"\nwrote {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

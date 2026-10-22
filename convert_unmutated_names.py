"""
convert_unmutated_names.py — rewrite unmutated-GT method keys from the JVM
descriptor form into our 'Class:method(paramTypes)' form.

  in : org.apache.commons.lang3.LocaleUtils.availableLocaleList()Ljava/util/List;
  out: org.apache.commons.lang3.LocaleUtils:availableLocaleList()

  in : org.apache.commons.lang3.StringUtils.replace(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;I)Ljava/lang/String;
  out: org.apache.commons.lang3.StringUtils:replace(java.lang.String,java.lang.String,java.lang.String,int)

Rules: '.' before the method name becomes ':'; the trailing return descriptor is
dropped; JVM parameter descriptors are decoded (primitives -> keywords,
Lpkg/Cls; -> pkg.Cls, leading '[' -> '[]'). Inner-class '$' is preserved.

Default is a DRY RUN (prints samples + stats). Pass --apply to rewrite the
given filtered file in place. Appending the converted GT into model JSONs is a
separate step — see append_unmutated_gt.py.

Usage:
  python convert_unmutated_names.py <filtered.json> [--apply]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

DEFAULT_FILTERED = "data/raw/Lang_unmutated_method_coverage_filtered.json"

_PRIM = {
    "B": "byte", "C": "char", "D": "double", "F": "float",
    "I": "int", "J": "long", "S": "short", "Z": "boolean", "V": "void",
}


def _decode_params(desc: str) -> list:
    """Decode the parameter descriptors between '(' and ')'."""
    inner = desc[desc.index("(") + 1: desc.index(")")]
    out, i, n = [], 0, len(inner)
    while i < n:
        dims = 0
        while i < n and inner[i] == "[":
            dims += 1
            i += 1
        c = inner[i]
        if c == "L":
            semi = inner.index(";", i)
            t = inner[i + 1:semi].replace("/", ".")
            i = semi + 1
        elif c in _PRIM:
            t = _PRIM[c]
            i += 1
        else:
            raise ValueError(f"unknown descriptor char {c!r} in {inner!r}")
        out.append(t + "[]" * dims)
    return out


def convert_name(name: str) -> str:
    """JVM-descriptor signature -> 'Class:method(paramTypes)'. Returns the input
    unchanged if it has no '(' (already converted or not a descriptor)."""
    if "(" not in name:
        return name
    paren = name.index("(")
    prefix, desc = name[:paren], name[paren:]
    if "." not in prefix or ")" not in desc:
        return name
    cls, method = prefix.rsplit(".", 1)
    return f"{cls}:{method}({','.join(_decode_params(desc))})"


def convert_method_coverage(mc: dict) -> dict:
    """Rewrite method_coverage keys to 'Class:method(paramTypes)'.

    When two JVM signatures collapse to one converted name — covariant-return
    bridge methods share name+params and differ only in the (dropped) return
    type — their coverage entries are UNIONED (dedup, line-sorted) so no executed
    line is lost."""
    merged: dict = {}
    for k, entries in mc.items():
        nk = convert_name(k)
        bucket = merged.setdefault(nk, [])
        for e in (entries if isinstance(entries, list) else [entries]):
            if e not in bucket:
                bucket.append(e)

    def _lineno(e):
        head = e.split("|", 1)[0] if isinstance(e, str) else ""
        return int(head) if head.lstrip("-").isdigit() else 0

    return {k: sorted(v, key=_lineno) for k, v in merged.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("filtered", nargs="?", default=DEFAULT_FILTERED,
                    help="filtered unmutated coverage JSON to rewrite in place")
    ap.add_argument("--apply", action="store_true",
                    help="Rewrite the file in place (default is a dry run).")
    args = ap.parse_args()

    data = json.load(open(args.filtered))
    bugs = data["bugs"]

    total = converted = unchanged = 0
    failures = []
    samples = []
    for bug in bugs.values():
        mc = bug.get("method_coverage")
        if not isinstance(mc, dict):
            continue
        for k in mc:
            total += 1
            try:
                nk = convert_name(k)
            except Exception as e:
                failures.append((k, str(e)))
                continue
            if nk != k:
                converted += 1
                if len(samples) < 12 and ("(" in k and k[k.index("(") + 1] != ")"):
                    samples.append((k, nk))  # prefer param-bearing examples
            else:
                unchanged += 1

    print(f"{args.filtered}")
    print(f"methods: {total} | converted: {converted} | unchanged: {unchanged} "
          f"| parse failures: {len(failures)}")
    print("--- sample conversions (param-bearing) ---")
    for a, b in samples:
        print(f"  {a}\n   -> {b}")
    if failures:
        print("--- FAILURES (left as-is) ---")
        for k, e in failures[:20]:
            print(f"  {k}  ({e})")

    if not args.apply:
        print("(dry run — pass --apply to write)\n")
        return

    if failures:
        print("⚠ refusing to --apply with parse failures; fix the parser first.")
        sys.exit(1)

    for bug in bugs.values():
        if isinstance(bug.get("method_coverage"), dict):
            bug["method_coverage"] = convert_method_coverage(bug["method_coverage"])

    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(args.filtered) or ".", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, args.filtered)
    print(f"✓ rewrote {args.filtered}\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""mutation_resolver.py — resolve and apply Major mutations from
data/raw/<Proj>_mutation_info.json.

Why this exists
---------------
callgraph_tools._apply_mutation resolves mutations from the `mutation` field
embedded in <Proj>-all_methods.json, using `idx = line_no - start_line` with no
notion of which FILE the line belongs to. Measured against the oracle, that
applies the mutation for only 4.0% of Math and 9.2% of Gson mutated methods --
the rest are silently skipped because the computed index falls outside the body.

<Proj>_mutation_info.json carries `target_file`, which disambiguates the class,
plus `before`/`after` text that lets an application be *verified* rather than
trusted. Filtering by target_file first raises the hit rate to 71-94%:

    project   embedded field   this resolver
    Gson           9.2%           86.7%
    Math           4.0%           76.1%
    Lang            n/a           80.3%
    Chart          44.2%          90.7%
    Cli             9.8%          94.2%
    Csv            14.3%          92.3%

The residual misses are overwhelmingly methods absent from the callgraph index,
not defects in this file.

Scope
-----
Used by the fine-tuning dataset builder ONLY. callgraph_tools.py is deliberately
left untouched: it is the path that produced the published numbers, so changing
it would silently move results. See the train/serve caveat in build_sft_dataset.

Shape of <Proj>_mutation_info.json:
    [ { "project_bug_name": "Gson-7",
        "test_ran": ..., "test_definition": ...,
        "mutants": [ { "mutant_id": "Gson-7_487|504",
                       "mutations": [ {"target_file": "com/google/gson/stream/JsonReader.java",
                                       "line": "736", "mutator": "STD",
                                       "offset": "24654",
                                       "before": "peekedLong = ...;",
                                       "after": "<NO-OP>"} ] } ] } ]
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

NO_OP = "<NO-OP>"

_ws = lambda s: re.sub(r"\s+", "", s or "")  # noqa: E731


def target_file_to_class(target_file: str) -> str:
    """'com/google/gson/stream/JsonReader.java' -> 'com.google.gson.stream.JsonReader'"""
    if not target_file:
        return ""
    tf = target_file.replace("\\", "/")
    if tf.endswith(".java"):
        tf = tf[: -len(".java")]
    return tf.replace("/", ".")


def load_mutation_info(project: str, raw_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    """-> {mutant_id: [mutation, ...]}. Empty dict if the file is absent."""
    path = raw_dir / f"{project}_mutation_info.json"
    if not path.exists():
        return {}
    out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for bug in json.load(open(path)):
        for mutant in bug.get("mutants") or []:
            mid = mutant.get("mutant_id")
            if not mid:
                continue
            out[mid].extend(mutant.get("mutations") or [])
    return dict(out)


def render_after(before: str, after: str) -> str:
    """Major writes `<NO-OP>` for statement deletion (STD). Render it as the
    commented-out original, matching what the embedded-field path produced, so
    the model sees the statement is present-but-disabled rather than a line that
    silently vanished."""
    if (after or "").strip() == NO_OP:
        return f"/*{before}*/"
    return after


def _locate(lines: List[str], before: str, expected_idx: int) -> Tuple[Optional[int], str]:
    """Find the body row to edit. Returns (index, how) — how is one of
    'exact', 'normalised', 'unique-elsewhere', or '' when not found.

    Line numbers are trustworthy when the text is present: measured offset from
    `line - start_line` is 0 in the overwhelming majority. So try the expected
    row first and only then widen, and never accept an ambiguous match.
    """
    if not before:
        return None, ""
    if 0 <= expected_idx < len(lines):
        if before in lines[expected_idx]:
            return expected_idx, "exact"
        if _ws(before) and _ws(before) in _ws(lines[expected_idx]):
            return expected_idx, "normalised"
    nb = _ws(before)
    if nb:
        hits = [i for i, l in enumerate(lines) if nb in _ws(l)]
        if len(hits) == 1:            # only accept an unambiguous fallback
            return hits[0], "unique-elsewhere"
    return None, ""


def apply_mutations(
    body: str,
    sig: str,
    start_line: int,
    mutations: List[Dict[str, Any]],
    stats: Optional[Dict[str, int]] = None,
) -> Tuple[str, int]:
    """Apply every mutation of this mutant that lands in `sig`'s body.

    `sig` is 'pkg.Class:method(params)'; only mutations whose target_file maps to
    that class are considered. Returns (body, n_applied).
    """
    if not body or not mutations:
        return body, 0

    cls = sig.split(":", 1)[0]
    lines = body.splitlines()
    end_line = start_line + len(lines) - 1
    applied = 0

    for mut in mutations:
        if target_file_to_class(mut.get("target_file", "")) != cls:
            continue
        try:
            line = int(mut.get("line"))
        except (TypeError, ValueError):
            if stats is not None:
                stats["mut_bad_line"] += 1
            continue
        if not (start_line <= line <= end_line):
            continue                      # mutation is in another method of this class

        before = (mut.get("before") or "").strip()
        idx, how = _locate(lines, before, line - start_line)
        if idx is None:
            if stats is not None:
                stats["mut_text_not_found"] += 1
            continue

        after = render_after(before, (mut.get("after") or "").strip())
        if before in lines[idx]:
            lines[idx] = lines[idx].replace(before, after, 1)
        else:
            # whitespace-normalised match: the source spelling differs from
            # Major's, so a substring replace would not fire. Annotate instead of
            # corrupting the line.
            lines[idx] = f"{lines[idx]}  // MUTATION: {after}"
        applied += 1
        if stats is not None:
            stats[f"mut_applied_{how}"] += 1

    return "\n".join(lines), applied

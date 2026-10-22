#!/usr/bin/env python3
"""mutant_labels.py — per-mutant metadata and ground truth for the mutated FL arm.

The unmutated Stage-2 arm has one instance per bug and one ground truth (the
faulty method from the faulty_lines.json diff hunks). A mutant run has TWO
plausible targets, because the source the agent sees is the buggy version with
an extra mutation injected on top:

  mutation target   the method PIT mutated  (this file)
  bug target        the method the Defects4J fix touches (score_suspects.faulty_methods)

They are scored separately. They are NOT disjoint: for ~36% of Lang mutants PIT
mutated a method the real fix also touches, so a single ranking can hit both.
`overlaps_bug` marks those instances so the two numbers are never read as
independent evidence.

Label source, in order of preference:
  data/raw/<P>_mutation_info.json   authoritative: every mutation carries
                                    target_file + absolute line. The method is
                                    whichever callgraph entry's line span
                                    contains that line -- the same technique
                                    faulty_methods() uses for diff hunks.
  /mnt/data/mutated_codes4/...      the oracle's own `method_mutated` list,
                                    unioned in where present. It covers only
                                    ~54% of the mutants we have predictions for
                                    (the mutant-ID enumerations differ), so it
                                    supplements rather than replaces.

UNLOCALIZABLE MUTANTS ARE NOT HIDDEN. ~8% of Lang mutants hit a method on an
INNER class (FastDateFormat$TwoDigitNumberField, FastDateParser$TextStrategy),
and the callgraph has no entry for any inner class -- so neither this resolver
nor the FL agent's own get_method_definition can reach them. Those get
source='none' and must be excluded from the mutation-target denominator and
reported, not silently counted as misses.
"""
from __future__ import annotations

import glob
import json
import os
from functools import lru_cache

from score_suspects import bare

MUT_INFO = "data/raw/{p}_mutation_info.json"
ORACLE_DIRS = ("/mnt/data/mutated_codes4", "/mnt/data/mutated_codes")
CG = "data/raw/{p}-all_methods.json"


def version_of(mutant_id: str) -> str:
    """'Lang-10_104|121' -> 'Lang-10'."""
    return str(mutant_id).split("_", 1)[0]


def bug_of(mutant_id: str) -> str:
    """'Lang-10_104|121' -> '10'."""
    return version_of(mutant_id).partition("-")[2]


def safe_name(mutant_id: str) -> str:
    """Filename-safe mutant id; '|' is legal on Linux but awkward everywhere else."""
    return str(mutant_id).replace("|", "_")


@lru_cache(maxsize=None)
def _spans(project: str) -> dict[str, list[tuple[str, int, int]]]:
    """{version: [(signature, first_line, last_line), ...]}"""
    out: dict[str, list[tuple[str, int, int]]] = {}
    for ver, entries in json.load(open(CG.format(p=project))).items():
        rows = []
        for m in entries or []:
            span = m.get("lines")
            if isinstance(span, str) and "-" in span:
                try:
                    lo, hi = (int(x) for x in span.split("-", 1))
                except ValueError:
                    continue
                rows.append((m.get("method", ""), lo, hi))
        out[ver] = rows
    return out


@lru_cache(maxsize=None)
def mutation_info(project: str) -> dict[str, dict]:
    """{mutant_id: {'mutations': [...], 'test_ran': str, 'test_definition': str}}"""
    out = {}
    path = MUT_INFO.format(p=project)
    if not os.path.exists(path):
        return out
    for e in json.load(open(path)):
        for m in e.get("mutants") or []:
            out[m["mutant_id"]] = {
                "mutations": m.get("mutations") or [],
                "test_ran": e.get("test_ran") or "",
                "test_definition": e.get("test_definition") or "",
            }
    return out


@lru_cache(maxsize=None)
def oracle_mutants(project: str) -> dict[str, dict]:
    """{mutant_id: oracle record} from the mutated_codes dumps. First dir wins."""
    out: dict[str, dict] = {}
    for d in ORACLE_DIRS:
        for f in glob.glob(f"{d}/{project}_*_mutant_coverage.json"):
            try:
                j = json.load(open(f))
            except (OSError, ValueError):
                continue
            for m in j.get("mutants") or []:
                out.setdefault(m["mutant_id"], m)
    return out


def _cls_of(target_file: str) -> str:
    return (target_file or "").removesuffix(".java").split("/")[-1]


@lru_cache(maxsize=None)
def mutated_methods(project: str) -> dict[str, dict]:
    """{mutant_id: {'keys': {(class_short, method)}, 'sigs': [...], 'source': str}}

    source is 'info', 'mc4', 'info+mc4' or 'none'. 'none' means no callgraph
    method contains the mutation site -- an inner-class method the agent cannot
    fetch either, not a labelling failure to work around.
    """
    spans = _spans(project)
    oracle = oracle_mutants(project)
    out = {}
    for mid, rec in mutation_info(project).items():
        sigs, keys = set(), set()
        for mu in rec["mutations"]:
            cls = _cls_of(mu.get("target_file"))
            try:
                line = int(mu.get("line"))
            except (TypeError, ValueError):
                continue
            for sig, lo, hi in spans.get(version_of(mid), []):
                # Exact simple-name match, NOT endswith: 'RandomStringUtils'
                # endswith 'StringUtils', which silently attributed every
                # StringUtils mutation to RandomStringUtils methods that merely
                # happened to span the same line numbers.
                if sig.split(":")[0].split(".")[-1] == cls and lo <= line <= hi:
                    sigs.add(sig)
                    keys.add(bare(sig))
        source = "info" if keys else ""

        o = oracle.get(mid)
        if o and o.get("method_mutated"):
            cls = _cls_of(o.get("target_file")).lower()
            extra = {(cls, str(n).split("(")[0].strip().lower())
                     for n in o["method_mutated"] if str(n).strip()}
            if extra - keys:
                source = f"{source}+mc4" if source else "mc4"
            keys |= extra

        out[mid] = {"keys": keys, "sigs": sorted(sigs), "source": source or "none"}
    return out


def mutant_traces(project: str, trace_lines: int = 15) -> dict[str, str]:
    """{mutant_id: the MUTANT's own failure trace}, where the oracle recorded one.

    Only ~50% of the mutants we have predictions for appear in the oracle dumps,
    so callers fall back to the bug's unmutated trace and record which they used
    -- a mutant can fail differently from the bug it was injected into, and
    mixing the two silently would confound the evidence the agent is given.

    The dumps do not agree on the field name: Lang's records call it
    test_failure_reason, Chart's call it stack_trace (same junit text, same
    shape). Read either, or Chart silently gets 0 own traces and every mutant
    falls back to its bug's unmutated trace. No project carries both fields, so
    the order below never changes what Lang returns.
    """
    out = {}
    for mid, rec in oracle_mutants(project).items():
        t = ""
        for field in ("test_failure_reason", "stack_trace"):
            t = (rec.get(field) or "").strip()
            if t:
                break
        if t:
            out[mid] = "\n".join(t.splitlines()[:trace_lines])
    return out


def mutant_tests(project: str) -> dict[str, tuple[str, str]]:
    """{mutant_id: (test_name, test_definition)} from the mutation-info file."""
    return {mid: (r["test_ran"], r["test_definition"])
            for mid, r in mutation_info(project).items()}


if __name__ == "__main__":
    import collections
    import sys

    proj = sys.argv[1] if len(sys.argv) > 1 else "Lang"
    lab = mutated_methods(proj)
    tr = mutant_traces(proj)
    print(f"{proj}: {len(lab)} mutants in mutation_info, "
          f"{len(oracle_mutants(proj))} in the oracle dumps, {len(tr)} with a trace")
    print(collections.Counter(v["source"] for v in lab.values()).most_common())

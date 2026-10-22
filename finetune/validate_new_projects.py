#!/usr/bin/env python3
"""validate_new_projects.py — schema-check a project's NavBench artifacts before
they are used to build fine-tuning data.

Read-only. Nothing is written or repaired; problems are reported and the exit
code is non-zero so a caller can gate on it.

Run this the moment a new training project (Compress, JacksonXml, ...) lands in
data/raw/ + data/output/. A freshly generated project that looks fine but has a
subtly wrong method-name separator or an all-empty ground truth will silently
produce a useless teacher sweep hours later.

Four artifacts are required per project:

  data/raw/<Proj>-all_methods.json      callgraph + method bodies
      { "<Proj>-<n>": [ {"method": "pkg.Class:name(argTypes)",
                          "lines": [...], "body": "...",
                          "mutation": [...]        # only on mutated entries
                         }, ... ], ... }
      Top level is ALWAYS a dict of bug-version keys -> list (plan.md Gotcha #2:
      reading only the first key silently drops ~98% of entries).

  data/raw/<Proj>_test_def.json         per-bug failing tests + mutant ids
      [ {"project_bug_name", "project_name", "bug_number", "mutant_ids",
         "num_mutants", "failed_tests", "num_failed_tests", "test_definitions"} ]

  data/raw/<Proj>_mutation_info.json    Major mutation metadata
      [ {"project_bug_name", "test_ran", "test_definition",
         "mutants": [ {"mutant_id", "mutations": [{"target_file","line",
                        "mutator","offset", ...}]} ]} ]

  data/output/<Proj>_Method_Coverage.json   the mutant ground-truth oracle
      [ {"mutant_id": "<Proj>-<bug>_<m>|<m>|<m>",
         "method_coverage": {"pkg.Class:name(argTypes)": ["LINE|HITS", ...]}} ]

Note on method-name separators: plan.md documents ground truth as dot-separated
with JVM descriptors (`Class.method(Desc)V`). That is the *raw Cobertura* form.
By the time coverage reaches data/output/<Proj>_Method_Coverage.json it has been
normalised to the same colon + Java-parameter-name form the callgraph uses
(`pkg.Class:method(java.lang.String)`), which is what this script expects and
what makes GT and predictions comparable. A new project supplying raw Cobertura
names will fail the separator check here rather than scoring near zero later.

Usage:
  python finetune/validate_new_projects.py                  # all projects found
  python finetune/validate_new_projects.py Compress Jsoup   # named projects
  python finetune/validate_new_projects.py --repo-root /path/to/repo
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

# A normalised method key: "pkg.Class:method(argTypes)" — colon between class and
# method, no JVM descriptor. Constructors appear as <init> / <clinit>.
METHOD_KEY_RE = re.compile(r"^[\w.$\[\]]+:(?:<init>|<clinit>|[\w$]+)\(.*\)$")

# A coverage entry: "LINE|HITS" or "LINE|HITS|(cov/total)|(0:c/2, ...)"
COVERAGE_ENTRY_RE = re.compile(r"^\d+\|\d+(\|.*)?$")

BODY_MISSING = "BODY_NOT_FOUND"


class Report:
    """Collects findings for one project. Errors gate; warnings inform."""

    def __init__(self, project: str) -> None:
        self.project = project
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.facts: list[str] = []

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def fact(self, msg: str) -> None:
        self.facts.append(msg)

    @property
    def ok(self) -> bool:
        return not self.errors

    def render(self) -> str:
        icon = "PASS" if self.ok else "FAIL"
        out = [f"[{icon}] {self.project}"]
        for f in self.facts:
            out.append(f"       {f}")
        for w in self.warnings:
            out.append(f"  warn  {w}")
        for e in self.errors:
            out.append(f"  ERROR {e}")
        return "\n".join(out)


def _load_json(path: Path, rep: Report, label: str) -> Any | None:
    if not path.exists():
        rep.error(f"{label}: missing file {path}")
        return None
    try:
        with path.open() as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        rep.error(f"{label}: not valid JSON ({exc})")
    except OSError as exc:
        rep.error(f"{label}: unreadable ({exc})")
    return None


def check_all_methods(path: Path, rep: Report) -> dict[str, set[str]]:
    """Validate the callgraph/bodies file. Returns {bug_version: {method_key}}."""
    data = _load_json(path, rep, "all_methods")
    if data is None:
        return {}

    if not isinstance(data, dict):
        # This is Gotcha #2 in plan.md, and the single most damaging shape error:
        # a list here means every consumer sees one bug version instead of all.
        rep.error(
            f"all_methods: top level is {type(data).__name__}, expected dict of "
            "bug-version -> list (plan.md Gotcha #2)"
        )
        return {}

    methods_by_bug: dict[str, set[str]] = {}
    total = missing_body = bad_key = mutated = 0

    for bug, entries in data.items():
        if not isinstance(entries, list):
            rep.error(f"all_methods: bug {bug!r} maps to {type(entries).__name__}, expected list")
            continue
        keys: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                rep.error(f"all_methods: bug {bug!r} contains a non-dict entry")
                break
            total += 1
            method = entry.get("method")
            if not method:
                rep.error(f"all_methods: entry in bug {bug!r} has no 'method'")
                continue
            if not METHOD_KEY_RE.match(method):
                bad_key += 1
            else:
                keys.add(method)
            body = entry.get("body")
            if body is None:
                rep.error(f"all_methods: {method} in bug {bug!r} has no 'body'")
            elif body == BODY_MISSING:
                missing_body += 1
            if entry.get("mutation"):
                mutated += 1
        methods_by_bug[bug] = keys

    rep.fact(f"all_methods: {len(data)} bug versions, {total} method entries")
    if mutated:
        rep.fact(f"all_methods: {mutated} entries carry a 'mutation' field")

    if bad_key:
        rep.error(
            f"all_methods: {bad_key}/{total} method names are not "
            "'pkg.Class:method(argTypes)' — check the class:method separator"
        )
    if missing_body:
        pct = 100.0 * missing_body / total if total else 0.0
        msg = f"all_methods: {missing_body}/{total} ({pct:.1f}%) bodies are {BODY_MISSING}"
        # These entries are skipped by the pipeline; a few is normal, most is not.
        (rep.error if pct > 50 else rep.warn)(msg)

    empty = [b for b, k in methods_by_bug.items() if not k]
    if empty:
        rep.warn(f"all_methods: {len(empty)} bug versions have no usable methods: {empty[:5]}")

    return methods_by_bug


def check_test_def(path: Path, rep: Report) -> dict[str, list[str]]:
    """Validate the test-definition file. Returns {bug_version: [mutant_id]}."""
    data = _load_json(path, rep, "test_def")
    if data is None:
        return {}

    if not isinstance(data, list):
        rep.error(f"test_def: top level is {type(data).__name__}, expected list")
        return {}

    required = {"project_bug_name", "project_name", "bug_number", "mutant_ids", "failed_tests"}
    mutants_by_bug: dict[str, list[str]] = {}
    no_tests = no_defs = 0

    for rec in data:
        if not isinstance(rec, dict):
            rep.error("test_def: contains a non-dict record")
            continue
        missing = required - rec.keys()
        if missing:
            rep.error(f"test_def: record {rec.get('project_bug_name', '?')} missing {sorted(missing)}")
            continue
        bug = rec["project_bug_name"]
        mutants_by_bug[bug] = list(rec.get("mutant_ids") or [])
        if not rec.get("failed_tests"):
            no_tests += 1
        if not rec.get("test_definitions"):
            no_defs += 1

    total_mutants = sum(len(v) for v in mutants_by_bug.values())
    rep.fact(f"test_def: {len(mutants_by_bug)} bug versions, {total_mutants} mutant ids")
    if no_tests:
        # Without a failing test there is no execution to reconstruct.
        rep.error(f"test_def: {no_tests} bug versions have no failed_tests")
    if no_defs:
        rep.warn(f"test_def: {no_defs} bug versions have no test_definitions (test body unavailable)")

    return mutants_by_bug


def check_mutation_info(path: Path, rep: Report) -> set[str]:
    """Validate the Major mutation-metadata file. Returns the set of mutant ids."""
    data = _load_json(path, rep, "mutation_info")
    if data is None:
        return set()

    if not isinstance(data, list):
        rep.error(f"mutation_info: top level is {type(data).__name__}, expected list")
        return set()

    ids: set[str] = set()
    operators: set[str] = set()
    for rec in data:
        if not isinstance(rec, dict):
            rep.error("mutation_info: contains a non-dict record")
            continue
        for mut in rec.get("mutants") or []:
            mid = mut.get("mutant_id")
            if mid:
                ids.add(mid)
            for m in mut.get("mutations") or []:
                if m.get("mutator"):
                    operators.add(m["mutator"])

    rep.fact(f"mutation_info: {len(data)} bug versions, {len(ids)} mutant ids")
    if operators:
        rep.fact(f"mutation_info: operators present: {', '.join(sorted(operators))}")
    else:
        rep.warn("mutation_info: no mutation operators found — per-operator analysis will be empty")
    return ids


def check_ground_truth(path: Path, rep: Report) -> dict[str, dict[str, list[str]]]:
    """Validate the mutant coverage oracle. Returns {mutant_id: method_coverage}."""
    data = _load_json(path, rep, "ground_truth")
    if data is None:
        return {}

    if not isinstance(data, list):
        rep.error(
            f"ground_truth: top level is {type(data).__name__}, expected list of "
            "{'mutant_id', 'method_coverage'}"
        )
        return {}

    gt: dict[str, dict[str, list[str]]] = {}
    empty = bad_key = bad_entry = 0

    for rec in data:
        if not isinstance(rec, dict) or "mutant_id" not in rec:
            rep.error("ground_truth: record without a 'mutant_id'")
            continue
        cov = rec.get("method_coverage") or {}
        if not isinstance(cov, dict):
            rep.error(f"ground_truth: {rec['mutant_id']} method_coverage is not a dict")
            continue
        if not cov:
            empty += 1
        for mkey, entries in cov.items():
            if not METHOD_KEY_RE.match(mkey):
                bad_key += 1
            if not isinstance(entries, list):
                bad_entry += 1
                continue
            for e in entries:
                if not isinstance(e, str) or not COVERAGE_ENTRY_RE.match(e):
                    bad_entry += 1
                    break
        gt[rec["mutant_id"]] = cov

    rep.fact(f"ground_truth: {len(gt)} mutants, {len(gt) - empty} with non-empty coverage")

    if bad_key:
        # The classic failure: raw Cobertura names (dots + JVM descriptors) that
        # never match the colon-form the callgraph and predictions use.
        rep.error(
            f"ground_truth: {bad_key} method keys are not 'pkg.Class:method(argTypes)'. "
            "Raw Cobertura names (Class.method(Desc)V) must be normalised first "
            "(plan.md Gotcha #7)"
        )
    if bad_entry:
        rep.error(f"ground_truth: {bad_entry} coverage lists have malformed 'LINE|HITS' entries")
    if empty:
        pct = 100.0 * empty / len(gt) if gt else 0.0
        msg = f"ground_truth: {empty}/{len(gt)} ({pct:.1f}%) mutants have empty coverage"
        # Existing projects sit at 3-6% (crashed/timed-out runs); much more than
        # that means the coverage collection itself did not work.
        (rep.error if pct > 25 else rep.warn)(msg)

    return gt


def cross_check(
    rep: Report,
    methods_by_bug: dict[str, set[str]],
    mutants_by_bug: dict[str, list[str]],
    mutation_ids: set[str],
    gt: dict[str, dict[str, list[str]]],
) -> int:
    """Check the four files agree with each other. Returns the usable-instance count."""
    if not (methods_by_bug and mutants_by_bug and gt):
        return 0

    bugs_cg = set(methods_by_bug)
    bugs_td = set(mutants_by_bug)
    only_td = bugs_td - bugs_cg
    if only_td:
        rep.error(
            f"cross-check: {len(only_td)} bug versions in test_def have no callgraph "
            f"entry, e.g. {sorted(only_td)[:5]} — their tasks cannot be built"
        )

    td_ids = {m for ids in mutants_by_bug.values() for m in ids}
    gt_ids = set(gt)
    if mutation_ids:
        missing_meta = gt_ids - mutation_ids
        if missing_meta:
            rep.warn(
                f"cross-check: {len(missing_meta)} ground-truth mutants absent from "
                "mutation_info — per-operator breakdowns will skip them"
            )
    orphan_gt = gt_ids - td_ids
    if orphan_gt:
        rep.warn(
            f"cross-check: {len(orphan_gt)} ground-truth mutants are not listed in "
            f"test_def mutant_ids, e.g. {sorted(orphan_gt)[:3]}"
        )

    # Do the GT method names actually exist in the callgraph? If separators or
    # parameter spellings differ, every method silently misses and recall is ~0.
    all_cg_methods = {m for keys in methods_by_bug.values() for m in keys}
    sampled = matched = 0
    for cov in gt.values():
        for mkey in cov:
            sampled += 1
            if mkey in all_cg_methods:
                matched += 1
        if sampled >= 500:
            break
    if sampled:
        rate = 100.0 * matched / sampled
        msg = f"cross-check: {matched}/{sampled} ({rate:.1f}%) sampled GT methods resolve in the callgraph"
        if rate < 25:
            rep.error(
                msg + " — name formats disagree between ground truth and callgraph "
                "(plan.md Gotcha #7)"
            )
        elif rate < 60:
            rep.warn(msg)
        else:
            rep.fact(msg)

    # A usable seed instance needs a non-empty oracle and a callgraph for its bug.
    usable = 0
    for mid, cov in gt.items():
        if not cov:
            continue
        bug = mid.split("_", 1)[0]
        if methods_by_bug.get(bug):
            usable += 1
    rep.fact(f"usable seed instances: {usable}")
    if usable == 0:
        rep.error("cross-check: no usable seed instances — nothing to generate traces from")
    return usable


def validate_project(project: str, repo_root: Path) -> tuple[Report, int]:
    rep = Report(project)
    raw = repo_root / "data" / "raw"
    out = repo_root / "data" / "output"

    methods_by_bug = check_all_methods(raw / f"{project}-all_methods.json", rep)
    mutants_by_bug = check_test_def(raw / f"{project}_test_def.json", rep)
    mutation_ids = check_mutation_info(raw / f"{project}_mutation_info.json", rep)
    gt = check_ground_truth(out / f"{project}_Method_Coverage.json", rep)

    usable = cross_check(rep, methods_by_bug, mutants_by_bug, mutation_ids, gt)
    return rep, usable


def discover_projects(repo_root: Path) -> list[str]:
    raw = repo_root / "data" / "raw"
    return sorted(p.name[: -len("-all_methods.json")] for p in raw.glob("*-all_methods.json"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("projects", nargs="*", help="project names (default: all found in data/raw/)")
    ap.add_argument("--repo-root", default=Path(__file__).resolve().parent.parent, type=Path)
    args = ap.parse_args()

    repo_root: Path = args.repo_root
    projects = args.projects or discover_projects(repo_root)
    if not projects:
        print(f"No projects found under {repo_root / 'data' / 'raw'}", file=sys.stderr)
        return 2

    reports = []
    total_usable = 0
    for project in projects:
        rep, usable = validate_project(project, repo_root)
        reports.append(rep)
        total_usable += usable
        print(rep.render())
        print()

    failed = [r.project for r in reports if not r.ok]
    print("-" * 60)
    print(f"{len(reports) - len(failed)}/{len(reports)} projects passed; "
          f"{total_usable} usable seed instances in total")
    if failed:
        print(f"failed: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

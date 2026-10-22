#!/usr/bin/env python3
"""build_seed_tasks.py — enumerate fine-tuning seed tasks and assign train /
validation / held-out splits.

Read-only with respect to existing data; writes one manifest under
data/finetune/. Nothing in data/raw/ or data/output/ is touched.

A seed task is one (project, bug_version, mutant_id, failing_test) tuple that
has a non-empty coverage oracle and a callgraph for its bug version — i.e. one
unit of work a teacher model can be asked to reconstruct. The manifest this
produces is the input to generate_teacher_traces.py.

Split policy
------------
Four of the paper's five evaluated projects are reserved for evaluation and are
NEVER trained on:

    Lang, Chart, Cli, Csv

Math and Gson are training projects. Math is one of the paper's five, so this is
a deliberate, informed trade: it buys ~5.2k training instances, and the cost is
that no fine-tuned number may be reported on Math. The four held-out projects
keep clean generalization claims and can be compared directly against the
paper's existing Table II/III baselines.

Any project not named above (Gson, plus newly generated ones such as Compress or
JacksonXml) is training data by default. New projects slot in with no code change.

Within training projects the train/validation split is by BUG VERSION, never by
mutant: mutants of one bug version share the same methods and bodies, so a
mutant-level split would put near-identical code on both sides.

Balancing
---------
The mutant pool is severely skewed and needs capping in two places:

  * Within a project. Math has a median of 7 mutants per bug version but a mean
    of 50 — Math-18 (1352) and Math-20 (1012) alone are ~45% of all Math mutants.
    Uncapped, a model would mostly learn those two bug versions. --max-per-version
    is the primary control.
  * Across projects. Math is ~97% of the current training pool even after
    per-version capping, so --max-per-project applies a ceiling on top, sampled
    evenly across that project's bug versions.

Only mutants are used as training instances. Unmutated baseline runs are excluded:
they are the condition the paper's Table II reports on, so training on them would
contaminate that comparison.

Usage:
  python finetune/build_seed_tasks.py
  python finetune/build_seed_tasks.py --max-per-version 30 --max-per-project 2000
  python finetune/build_seed_tasks.py --include-held-out   # also list eval tasks
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Paper projects reserved for evaluation. Never trained on.
HELD_OUT_PROJECTS = frozenset({"Lang", "Chart", "Cli", "Csv"})

# Paper projects knowingly used for training. Present so the manifest can record
# the trade explicitly and downstream reporting can refuse to quote a fine-tuned
# number for them.
CONTAMINATED_TRAIN_PROJECTS = frozenset({"Math"})

# Mutant ids for non-mutant baseline runs, excluded from training.
UNMUTATED_MARKERS = ("_original", "_unmutated")

SPLIT_TRAIN = "train"
SPLIT_VAL = "validation"
SPLIT_HELD_OUT = "held_out_eval"


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open() as fh:
        return json.load(fh)


def bug_of_mutant(mutant_id: str) -> str:
    """'Gson-7_487|504' -> 'Gson-7'. Mutant ids are '<Proj>-<bug>_<mutations>'."""
    return mutant_id.split("_", 1)[0]


def is_unmutated(mutant_id: str) -> bool:
    return any(marker in mutant_id for marker in UNMUTATED_MARKERS)


def build_project_tasks(project: str, repo_root: Path) -> tuple[list[dict], dict[str, int]]:
    """Enumerate usable seed tasks for one project.

    A task is usable only when it has a non-empty oracle, a callgraph for its bug
    version, and a failing test to reconstruct.
    """
    raw = repo_root / "data" / "raw"
    out = repo_root / "data" / "output"

    callgraph = load_json(raw / f"{project}-all_methods.json")
    test_def = load_json(raw / f"{project}_test_def.json")
    ground_truth = load_json(out / f"{project}_Method_Coverage.json")

    if not isinstance(callgraph, dict):
        raise ValueError(
            f"{project}: all_methods must be a dict of bug-version -> list "
            "(plan.md Gotcha #2). Run finetune/validate_new_projects.py first."
        )

    bugs_with_methods = {bug for bug, entries in callgraph.items() if entries}

    # Bug version -> the failing test we reconstruct. Where a bug has several
    # failing tests we take the first, matching bug_localization.py's convention
    # ("We trace the FIRST failing test").
    test_by_bug: dict[str, dict] = {}
    for rec in test_def:
        bug = rec.get("project_bug_name")
        failed = rec.get("failed_tests") or []
        if not bug or not failed:
            continue
        test_path = failed[0]
        body = ""
        for td in rec.get("test_definitions") or []:
            if td.get("test_path") == test_path:
                body = td.get("code") or ""
                break
        test_by_bug[bug] = {
            "failing_test": test_path,
            "test_definition": body,
            "num_failed_tests": len(failed),
        }

    stats: Counter[str] = Counter()
    tasks: list[dict] = []
    for rec in ground_truth:
        mutant_id = rec.get("mutant_id")
        if not mutant_id:
            stats["no_mutant_id"] += 1
            continue
        if is_unmutated(mutant_id):
            stats["unmutated_excluded"] += 1
            continue
        if not rec.get("method_coverage"):
            stats["empty_oracle"] += 1
            continue
        bug = bug_of_mutant(mutant_id)
        if bug not in bugs_with_methods:
            stats["no_callgraph"] += 1
            continue
        test = test_by_bug.get(bug)
        if not test:
            stats["no_failing_test"] += 1
            continue

        tasks.append(
            {
                "project": project,
                "bug_version": bug,
                "mutant_id": mutant_id,
                "failing_test": test["failing_test"],
                "test_definition": test["test_definition"],
                "num_failed_tests": test["num_failed_tests"],
                "num_gt_methods": len(rec["method_coverage"]),
                "is_held_out_project": project in HELD_OUT_PROJECTS,
            }
        )
        stats["usable"] += 1

    return tasks, dict(stats)


def apply_caps(
    tasks: list[dict], max_per_version: int | None, max_per_project: int | None, seed: int
) -> tuple[list[dict], dict[str, dict[str, int]]]:
    """Downsample training tasks so no bug version or project dominates.

    Held-out tasks are never capped — the evaluation set should stay complete.
    Per-project capping samples round-robin across that project's bug versions so
    the ceiling doesn't simply re-concentrate on the biggest versions.
    """
    rng = random.Random(seed)
    kept: list[dict] = []
    report: dict[str, dict[str, int]] = {}

    held_out = [t for t in tasks if t["is_held_out_project"]]
    kept.extend(held_out)

    by_project: dict[str, list[dict]] = defaultdict(list)
    for t in tasks:
        if not t["is_held_out_project"]:
            by_project[t["project"]].append(t)

    for project, project_tasks in sorted(by_project.items()):
        before = len(project_tasks)

        by_version: dict[str, list[dict]] = defaultdict(list)
        for t in project_tasks:
            by_version[t["bug_version"]].append(t)
        for group in by_version.values():
            rng.shuffle(group)

        if max_per_version:
            for version, group in by_version.items():
                by_version[version] = group[:max_per_version]
        after_version_cap = sum(len(g) for g in by_version.values())

        selected: list[dict] = []
        if max_per_project and after_version_cap > max_per_project:
            # Round-robin across bug versions so the ceiling keeps version
            # diversity rather than filling up from the largest versions.
            versions = sorted(by_version)
            rng.shuffle(versions)
            idx = 0
            while len(selected) < max_per_project and any(by_version[v] for v in versions):
                group = by_version[versions[idx % len(versions)]]
                if group:
                    selected.append(group.pop())
                idx += 1
        else:
            for group in by_version.values():
                selected.extend(group)

        kept.extend(selected)
        report[project] = {
            "before": before,
            "after_version_cap": after_version_cap,
            "final": len(selected),
            "bug_versions": len(by_version),
        }

    return kept, report


def assign_splits(tasks: list[dict], val_frac: float, seed: int) -> None:
    """Assign a split to each task in place.

    Held-out projects are reserved wholesale. Training projects are divided by bug
    version so that no bug version straddles train and validation.
    """
    by_project_bugs: dict[str, set[str]] = defaultdict(set)
    for t in tasks:
        if not t["is_held_out_project"]:
            by_project_bugs[t["project"]].add(t["bug_version"])

    val_bugs: set[str] = set()
    rng = random.Random(seed)
    for project, bugs in sorted(by_project_bugs.items()):
        ordered = sorted(bugs)
        rng.shuffle(ordered)
        # At least one validation bug version per project, but never all of them.
        n_val = min(max(1, round(len(ordered) * val_frac)), max(len(ordered) - 1, 0))
        val_bugs.update(ordered[:n_val])

    for t in tasks:
        if t["is_held_out_project"]:
            t["split"] = SPLIT_HELD_OUT
        elif t["bug_version"] in val_bugs:
            t["split"] = SPLIT_VAL
        else:
            t["split"] = SPLIT_TRAIN


def check_split_integrity(tasks: list[dict]) -> list[str]:
    """Assert the split policy actually holds. Returns a list of violations."""
    violations: list[str] = []

    leaked = sorted({t["project"] for t in tasks
                     if t["split"] in (SPLIT_TRAIN, SPLIT_VAL) and t["project"] in HELD_OUT_PROJECTS})
    if leaked:
        violations.append(
            f"held-out projects present in a training split: {leaked} — these are "
            "reserved for evaluation and must never be trained on"
        )

    unmutated = [t["mutant_id"] for t in tasks
                 if t["split"] != SPLIT_HELD_OUT and is_unmutated(t["mutant_id"])]
    if unmutated:
        violations.append(
            f"{len(unmutated)} unmutated baseline runs in a training split "
            f"(e.g. {unmutated[:3]}) — they are the paper's Table II condition"
        )

    # A bug version must not appear in more than one split.
    splits_by_bug: dict[tuple[str, str], set[str]] = defaultdict(set)
    for t in tasks:
        splits_by_bug[(t["project"], t["bug_version"])].add(t["split"])
    straddling = [f"{p}/{b}" for (p, b), s in splits_by_bug.items() if len(s) > 1]
    if straddling:
        violations.append(
            f"{len(straddling)} bug versions appear in multiple splits "
            f"(e.g. {straddling[:3]}) — mutants of one version share code"
        )

    if not any(t["split"] == SPLIT_TRAIN for t in tasks):
        violations.append("no training tasks were produced")

    return violations


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--projects", nargs="*", default=None,
                    help="projects to enumerate (default: every non-held-out project found)")
    ap.add_argument("--include-held-out", action="store_true",
                    help="also enumerate Lang/Chart/Cli/Csv, marked held_out_eval")
    ap.add_argument("--max-per-version", type=int, default=30,
                    help="cap mutants contributed by one bug version (0 = uncapped)")
    ap.add_argument("--max-per-project", type=int, default=None,
                    help="ceiling on a project's training tasks, sampled across its bug versions")
    ap.add_argument("--val-frac", type=float, default=0.15,
                    help="fraction of training bug versions held out for validation")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--output", type=Path, default=None,
                    help="manifest path (default: data/finetune/seed_tasks.json)")
    args = ap.parse_args()

    repo_root: Path = args.repo_root
    raw = repo_root / "data" / "raw"

    if args.projects:
        projects = list(args.projects)
    else:
        found = sorted(p.name[: -len("-all_methods.json")] for p in raw.glob("*-all_methods.json"))
        projects = [p for p in found if args.include_held_out or p not in HELD_OUT_PROJECTS]

    if not projects:
        print("No projects to enumerate.", file=sys.stderr)
        return 2

    all_tasks: list[dict] = []
    for project in projects:
        try:
            tasks, stats = build_project_tasks(project, repo_root)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[skip] {project}: {exc}", file=sys.stderr)
            continue
        all_tasks.extend(tasks)
        dropped = {k: v for k, v in stats.items() if k != "usable"}
        note = f"  (dropped: {dropped})" if dropped else ""
        print(f"  {project:<16} {stats.get('usable', 0):>5} usable{note}")

    if not all_tasks:
        print("No usable seed tasks found.", file=sys.stderr)
        return 2

    all_tasks, cap_report = apply_caps(
        all_tasks, args.max_per_version or None, args.max_per_project, args.seed
    )
    if cap_report:
        print("\n  balancing:")
        for project, r in sorted(cap_report.items()):
            print(f"    {project:<14} {r['before']:>5} -> {r['after_version_cap']:>5} "
                  f"(per-version cap) -> {r['final']:>5} final, "
                  f"across {r['bug_versions']} bug versions")

    assign_splits(all_tasks, args.val_frac, args.seed)

    violations = check_split_integrity(all_tasks)
    if violations:
        print("\nSPLIT INTEGRITY FAILED — manifest not written:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    counts = Counter(t["split"] for t in all_tasks)
    train_projects = sorted({t["project"] for t in all_tasks if t["split"] != SPLIT_HELD_OUT})
    contaminated = sorted(set(train_projects) & CONTAMINATED_TRAIN_PROJECTS)

    output = args.output or repo_root / "data" / "finetune" / "seed_tasks.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "metadata": {
            "seed": args.seed,
            "val_frac": args.val_frac,
            "max_per_version": args.max_per_version or None,
            "max_per_project": args.max_per_project,
            "held_out_projects": sorted(HELD_OUT_PROJECTS),
            "training_projects": train_projects,
            # Fine-tuned results must NOT be reported for these — they were trained on.
            "do_not_report_finetuned_on": contaminated,
            "unmutated_excluded": True,
            "counts": dict(counts),
            "balancing": cap_report,
        },
        "tasks": all_tasks,
    }
    with output.open("w") as fh:
        json.dump(manifest, fh, indent=2)

    print(f"\n  train      {counts.get(SPLIT_TRAIN, 0):>6}")
    print(f"  validation {counts.get(SPLIT_VAL, 0):>6}")
    if counts.get(SPLIT_HELD_OUT):
        print(f"  held out   {counts[SPLIT_HELD_OUT]:>6}  ({', '.join(sorted(HELD_OUT_PROJECTS))})")
    print(f"\n  split integrity OK — no held-out project in train/validation")
    if contaminated:
        print(f"  NOTE: trained on {', '.join(contaminated)} — do not report "
              f"fine-tuned numbers on {'it' if len(contaminated) == 1 else 'them'}")
    print(f"  wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

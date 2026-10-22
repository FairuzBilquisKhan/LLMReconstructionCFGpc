#!/usr/bin/env python3
"""method_bodies_new.py — rebuild <Project>-all_methods.json from source, correctly.

Replaces method_bodies.py. Writes to *_new.json paths and never touches the
existing data/raw/*-all_methods.json, which feeds published numbers.

WHAT CHANGED AND WHY
--------------------
1. Inheritance      The old file had no class hierarchy, so callgraph_tools had
                    to guess whether PiePlot3D:drawBackground lived on Plot,
                    CategoryPlot or XYPlot. We now emit
                    <Project>-class_hierarchy_new.json alongside the methods.

2. Test-only methods  The old pipeline built its jar from dir.bin.classes and
                    derived methods from java-callgraph, so a production method
                    called ONLY by tests had no call edge and vanished
                    (org.jfree.chart.plot.PiePlot3D:getForegroundAlpha was one).
                    Parsing source directly makes call edges irrelevant --
                    every declaration is included whether or not anything
                    calls it.

3. Overloads        The old regex compared parameter types with packages
                    stripped and took the FIRST textual match, so
                    compareTo(Object) and compareTo(MutableFloat) were stored
                    with identical source (37 such pairs in Lang-8 alone). Each
                    declaration node is now its own body.

4. Dropped methods  The old header regex allowed one token for the return type,
                    so `Map<String, Integer> counts(..)` and
                    `@Deprecated public void legacy(..)` never matched. Of
                    112,465 stored methods only 248 (0.22%) had a multi-arg
                    generic return and zero had an annotated header.

5. Inner classes    `cls.split("$")[0]` filed Outer$Inner under Outer, so nested
                    methods collided and were deduped away (Lang-8 kept 6 of
                    2,013). Nesting now comes from the syntax tree.

6. <init>/<clinit>  human_readable_method produced `Bar:<init>(String)()`.
                    Constructors and static initializers are distinct node types
                    and are emitted in the callgraph's own form.

Source parsing needs no compile step. java-callgraph is now OPTIONAL and is used
only to ANNOTATE each method with `in_callgraph`, so the "only compiled methods"
filter can still be applied downstream without being the thing that decides which
methods exist. Enable with --with-callgraph (needs JAVA_CALLGRAPH_JAR or
tools/javacg-0.1-SNAPSHOT-static.jar); the jar is absent on this machine, so the
default run skips it and marks in_callgraph as null.

Fix 2 lives in that step: the jar is built from dir.bin.classes AND dir.bin.tests.
The old script used production classes only, so a production method called solely
by a test had no call edge and disappeared entirely.

Mutations are attached in the same pass (add_mutations.attach_mutations), joining
on (target_file, line) -> the method whose line range contains that line rather
than on method signature: the mutation tool writes `org.foo.Bar@method(args)`
while this file uses `org.foo.Bar$Inner:method(args)`, so signature matching would
be guesswork. Disable with --no-mutations.

Output
    data/raw/<Project>-all_methods_new.json      {version: [{method, lines, body, kind, mutation}]}
    data/raw/<Project>-class_hierarchy_new.json  {version: {fqcn: {extends, implements}}}

Usage
    python method_bodies_new.py --project Lang
    python method_bodies_new.py --project Lang --bugs 1,2,3 --workers 8
    python method_bodies_new.py --project Lang --include-tests
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

from java_methods import parse_java_file
from add_mutations import attach_mutations

REPO = Path(__file__).resolve().parent
D4J = os.environ.get("DEFECTS4J_EXECUTABLE", "defects4j")
RAW = REPO / "data" / "raw"


JAVACG_JAR = "/mnt/data/java-callgraph/target/javacg-0.1-SNAPSHOT-static.jar"


def resolve_jar() -> Path | None:
    env = os.environ.get("JAVA_CALLGRAPH_JAR")
    for c in ([Path(env)] if env else []) + [
            REPO / "tools" / JAVACG_JAR,
            REPO / "tools" / "java-callgraph" / "target" / JAVACG_JAR]:
        if c.exists():
            return c
    return None


def callgraph_signatures(work: Path, jar: Path) -> set:
    """Signatures javacg reports, from production AND test classes (Fix 2)."""
    import re as _re
    subprocess.run([D4J, "compile"], cwd=work, capture_output=True, text=True)
    class_dirs = [d for d in (_export(work, "dir.bin.classes"),
                              _export(work, "dir.bin.tests"))
                  if d and (work / d).is_dir()]
    if not class_dirs:
        return set()
    bundle = work / "all_classes.jar"
    first, *rest = class_dirs
    subprocess.run(["jar", "cf", str(bundle), "-C", str(work / first), "."],
                   capture_output=True, text=True)
    for extra in rest:                       # fold the test classes in too
        subprocess.run(["jar", "uf", str(bundle), "-C", str(work / extra), "."],
                       capture_output=True, text=True)
    if not bundle.exists():
        return set()
    try:
        r = subprocess.run(["java", "-jar", str(jar), str(bundle)],
                           capture_output=True, text=True, timeout=300)
    except Exception:
        return set()
    sigs = set()
    pat = _re.compile(r"([\w.$]+):([\w<>$]+)\(([^)]*)\)")
    for line in r.stdout.splitlines():
        for cls, meth, params in pat.findall(line):
            sigs.add(f"{cls}:{meth}({params})")
    return sigs


def _export(work: Path, prop: str) -> str:
    try:
        r = subprocess.run([D4J, "export", "-p", prop], cwd=work,
                           capture_output=True, text=True, check=True)
        return r.stdout.strip().splitlines()[-1].strip() if r.stdout.strip() else ""
    except Exception:
        return ""


def versions_for(project: str) -> List[str]:
    """Bug versions to rebuild — taken from the EXISTING callgraph so the new
    file is directly comparable, else from the test definitions."""
    old = RAW / f"{project}-all_methods.json"
    if old.exists():
        return sorted(json.load(open(old)).keys(),
                      key=lambda v: int(v.split("-")[1]))
    td = RAW / f"{project}_test_def.json"
    if td.exists():
        return sorted({f"{project}-{e['bug_number']}"
                       for e in json.load(open(td))},
                      key=lambda v: int(v.split("-")[1]))
    return []


def process_version(project: str, version: str, include_tests: bool,
                    with_callgraph: bool = False
                    ) -> Tuple[str, List[Dict], Dict, str]:
    """Checkout one buggy version, parse every .java under its source roots."""
    bug = version.split("-")[1]
    work = Path(tempfile.mkdtemp(prefix=f"{project}-{bug}b_"))
    try:
        r = subprocess.run(
            [D4J, "checkout", "-p", project, "-v", f"{bug}b", "-w", str(work)],
            capture_output=True, text=True)
        if r.returncode != 0:
            return version, [], {}, f"checkout failed: {r.stderr.strip()[:120]}"

        roots: List[Path] = []
        src = _export(work, "dir.src.classes")
        if src and (work / src).is_dir():
            roots.append(work / src)
        if include_tests:
            tst = _export(work, "dir.src.tests")
            if tst and (work / tst).is_dir():
                roots.append(work / tst)
        if not roots:
            return version, [], {}, "no source dir"

        methods: List[Dict] = []
        classes: Dict[str, Dict] = {}
        seen: set = set()
        for root in roots:
            for jf in root.rglob("*.java"):
                try:
                    ms, cs = parse_java_file(jf)
                except Exception as exc:                      # noqa: BLE001
                    print(f"    !! {version} {jf.name}: {type(exc).__name__}",
                          file=sys.stderr)
                    continue
                classes.update(cs)
                for m in ms:
                    # a signature can legitimately repeat across source roots
                    # (same class shadowed in tests); first declaration wins
                    if m["method"] in seen:
                        continue
                    seen.add(m["method"])
                    methods.append(m)
        # optional: annotate which methods javacg also reports (Fix 2 applies
        # here -- the jar now includes test classes, so entry points the tests
        # call are no longer invisible)
        jar = resolve_jar() if with_callgraph else None
        cg_sigs = callgraph_signatures(work, jar) if jar else None
        for m in methods:
            m["in_callgraph"] = (m["method"] in cg_sigs) if cg_sigs is not None else None

        return version, methods, classes, ""
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--bugs", default="", help="comma list, default: all")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--include-tests", action="store_true",
                    help="also parse test sources")
    ap.add_argument("--with-callgraph", action="store_true",
                    help="compile and run java-callgraph to set in_callgraph")
    ap.add_argument("--no-mutations", action="store_true",
                    help="skip attaching <Project>_mutation_info.json records")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    versions = versions_for(a.project)
    if a.bugs:
        want = {b.strip() for b in a.bugs.split(",") if b.strip()}
        versions = [v for v in versions if v.split("-")[1] in want]
    if not versions:
        print(f"no versions found for {a.project}", file=sys.stderr)
        return 1
    if a.with_callgraph and not resolve_jar():
        print("  !! --with-callgraph given but no javacg jar found; set "
              "JAVA_CALLGRAPH_JAR or drop it under tools/. in_callgraph=null.",
              file=sys.stderr)
    print(f"{a.project}: rebuilding {len(versions)} versions, workers={a.workers}"
          f"{'  [+callgraph]' if a.with_callgraph else ''}")

    methods_out: Dict[str, List[Dict]] = {}
    classes_out: Dict[str, Dict] = {}
    failed: List[str] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(process_version, a.project, v, a.include_tests,
                          a.with_callgraph): v for v in versions}
        done = 0
        for fut in as_completed(futs):
            version, methods, classes, err = fut.result()
            done += 1
            if err:
                failed.append(f"{version}: {err}")
                print(f"  [{done}/{len(versions)}] {version}  FAILED — {err}")
                continue
            methods_out[version] = methods
            classes_out[version] = classes
            print(f"  [{done}/{len(versions)}] {version}  "
                  f"{len(methods):6} methods, {len(classes):5} classes")

    if not a.no_mutations:
        info = RAW / f"{a.project}_mutation_info.json"
        if info.exists():
            stats = attach_mutations(methods_out, info)
            tot = stats["mutations_total"] or 1
            print(f"\nmutations: {stats['attached']}/{stats['mutations_total']} attached "
                  f"({100*stats['attached']/tot:.1f}%), "
                  f"{stats['entries_touched']} method entries carry one")
            if stats["line_outside_any_method"]:
                print(f"  {stats['line_outside_any_method']} mutation(s) sit outside every "
                      f"method (static field initialisers) — nothing to attach them to")
        else:
            print(f"\nno {info.name}; skipping mutation attachment", file=sys.stderr)

    out = Path(a.out) if a.out else RAW / f"{a.project}-all_methods_new.json"
    hier = out.with_name(f"{a.project}-class_hierarchy_new.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({v: methods_out[v] for v in sorted(methods_out,
               key=lambda x: int(x.split('-')[1]))},
              open(out, "w"), indent=1)
    json.dump(classes_out, open(hier, "w"), indent=1)

    total = sum(len(v) for v in methods_out.values())
    print(f"\nwrote {total} methods across {len(methods_out)} versions -> {out}")
    print(f"wrote class hierarchy -> {hier}")
    if failed:
        print(f"\n{len(failed)} version(s) failed:")
        for f in failed[:10]:
            print(f"  {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

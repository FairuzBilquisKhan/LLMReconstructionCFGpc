#!/usr/bin/env python3
"""gzoltar_ochiai.py -- SBFL (Ochiai) baseline over Defects4J bugs, via GZoltar 1.7.3.

The no-LLM baseline the Stage-2 FL arms are measured against: instead of asking a
model which methods are suspicious, run the real test suite under GZoltar and rank
every method by Ochiai.  Nothing here reads or writes any LLM output -- it produces
an independent ranking that score_suspects.py / score_fl.py can be joined against.

Per bug:  checkout <P>-<id>b -> compile -> listTestMethods -> run suite under the
GZoltar agent -> faultLocalizationReport at BOTH line and method granularity.

TWO METHOD-LEVEL SCORES ARE EMITTED, because they are not the same number and the
difference changes the ranking (Lang-1: max-of-lines puts the faulty createNumber
at rank 1, native method granularity puts it at rank 2 behind createInteger):

  ochiai_max_line   line-granularity Ochiai, aggregated per method by MAX.
                    A method inherits its most suspicious line, so a hot method
                    with one failing-test-only line still ranks top.  This is the
                    usual convention for method-level FL comparisons.
  ochiai_method     GZoltar's own method-granularity spectra: the method is one
                    component, so every passing test that entered it counts into
                    ep and dilutes the score.

Both come from ONE test-suite execution (the expensive part), so neither is a
second run -- the report step is re-run against the same .ser.

FAILING-TEST DEFINITION.  A test is treated as failing iff Defects4J lists it in
tests.trigger.  Anything else that fails is a broken/flaky test, not evidence of
this bug, and is dropped from the matrix (Lang-1 has exactly one such test,
StringEscapeUtilsTest#testLang708).  --trust-gzoltar-outcomes keeps GZoltar's own
pass/fail verdicts instead.  Scores are recomputed from matrix.txt under whichever
rule is in force; GZoltar's own ochiai.ranking.csv is kept alongside, unfiltered.

GZoltar drops tests that covered zero instrumented components (22 of 2295 on
Lang-1).  Passing ones are rank-neutral.  A dropped *trigger* test is fatal -- it
means no failing test reached instrumented code, every score is 0 -- so that case
is recorded as status "no_failing_coverage" and left out of the merged table.

    python gzoltar_ochiai.py --setup                       # fetch GZoltar once
    python gzoltar_ochiai.py --project Lang --workers 8
    python gzoltar_ochiai.py --project Csv --bugs 1,2,3 --keep-workdir

Output (nothing is written outside data/sbfl/):
    data/sbfl/<P>/<P>-<id>b/ochiai_methods.csv   one row per method, both scores
    data/sbfl/<P>/<P>-<id>b/ochiai_lines.csv     line-level scores
    data/sbfl/<P>/<P>-<id>b/meta.json            test counts, trigger tests, status
    data/sbfl/<P>/<P>-<id>b/sfl_{line,method}/   raw GZoltar artifacts (matrix,
                                                 spectra, tests, ranking) so any
                                                 other formula can be recomputed
                                                 without re-running the suite
    data/sbfl/<P>_ochiai_methods.json            merged, keyed '<P>-<id>'
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GZ_DIR = ROOT / "tools" / "gzoltar"
GZ_URL = ("https://github.com/GZoltar/gzoltar/releases/download/v1.7.3/"
          "gzoltar-1.7.3.202203230348.zip")
CLI_JAR = GZ_DIR / "lib" / "gzoltarcli.jar"
AGENT_JAR = GZ_DIR / "lib" / "gzoltaragent.jar"
OUT_ROOT = ROOT / "data" / "sbfl"
WORK_ROOT = Path(os.environ.get("D4J_WORK", "/mnt/data/d4j_gzoltar_work"))
D4J = os.environ.get("D4J_BIN", "defects4j")


# ---------------------------------------------------------------- setup

def setup() -> None:
    """Fetch and unpack GZoltar into tools/gzoltar/ (idempotent)."""
    if CLI_JAR.exists() and AGENT_JAR.exists():
        print(f"GZoltar already present at {GZ_DIR}")
        return
    GZ_DIR.mkdir(parents=True, exist_ok=True)
    zpath = GZ_DIR / "gzoltar.zip"
    print(f"downloading {GZ_URL}")
    urllib.request.urlretrieve(GZ_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(GZ_DIR)
    zpath.unlink()
    if not (CLI_JAR.exists() and AGENT_JAR.exists()):
        sys.exit(f"unpacked but jars missing under {GZ_DIR}")
    print(f"GZoltar 1.7.3 ready: {CLI_JAR}")


# ---------------------------------------------------------------- shell

def run(cmd, cwd=None, timeout=3600, env=None):
    return subprocess.run(cmd, cwd=cwd, timeout=timeout, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace")


def d4j_export(prop: str, cwd: Path) -> str:
    r = run([D4J, "export", "-p", prop], cwd=cwd, timeout=300)
    if r.returncode != 0:
        return ""
    # d4j prints warnings before the value; the value is the last non-empty line
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    return lines[-1].strip() if lines else ""


# ---------------------------------------------------------------- keys

COMP = re.compile(r"^(?P<cls>[^#]+)#(?P<meth>.+?)(?::(?P<line>\d+))?$")


def comp_to_method(comp: str) -> tuple[str, int | None]:
    """GZoltar 'pkg$Class#m(args):42' -> ('pkg.Class:m(args)', 42).

    GZoltar separates package from class with '$', which is also the nested-class
    separator, so only the FIRST '$' is rewritten -- 'a.b$Outer$Inner#m()' becomes
    'a.b.Outer$Inner:m()', which is how data/raw/<P>-all_methods.json spells it.
    """
    m = COMP.match(comp.strip())
    if not m:
        return comp.strip(), None
    cls = m.group("cls").replace("$", ".", 1)
    ln = int(m.group("line")) if m.group("line") else None
    meth = m.group("meth")
    # GZoltar spells a constructor 'ArrayUtils(int)'; the callgraph spells it
    # '<init>(int)'.  Without this, every constructor in the project fails to
    # join (242 of 2108 Lang-1 methods, nearly all of them constructors).
    simple = cls.rsplit(".", 1)[-1].rsplit("$", 1)[-1]
    if meth.startswith(simple + "("):
        meth = "<init>" + meth[len(simple):]
    return f"{cls}:{meth}", ln


# ---------------------------------------------------------------- spectra

def collapse_inner(method_key: str) -> str:
    """'a.b.Outer$1:m(x)' -> 'a.b.Outer:m(x)'.

    A FALLBACK join key, not a replacement.  GZoltar attributes a method to the
    class that really declares it, including anonymous and nested classes;
    data/raw/<P>-all_methods.json attributes those to the enclosing class (83 of
    2108 Lang-1 methods).  Collapsing is lossy -- two inner classes can declare
    the same signature -- so the true key stays in 'method' and this is offered
    beside it for consumers that key on the outer class.
    """
    cls, _, rest = method_key.partition(":")
    return f"{cls.split('$')[0]}:{rest}" if "$" in cls else method_key


def read_spectra(d: Path) -> list[str]:
    with open(d / "spectra.csv") as fh:
        return [l.strip() for i, l in enumerate(fh) if i and l.strip()]


def read_tests(d: Path) -> list[tuple[str, str]]:
    out = []
    with open(d / "tests.csv") as fh:
        for i, row in enumerate(csv.reader(fh)):
            if i == 0 or not row:
                continue
            out.append((row[0].strip(), row[1].strip()))
    return out


def read_matrix(d: Path) -> list[tuple[list[int], str]]:
    rows = []
    with open(d / "matrix.txt") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            rows.append(([int(x) for x in parts[:-1]], parts[-1]))
    return rows


def ochiai(ef: int, ep: int, total_fail: int) -> float:
    if ef == 0 or total_fail == 0:
        return 0.0
    den = math.sqrt(total_fail * (ef + ep))
    return ef / den if den else 0.0


def score_from_matrix(d: Path, trigger: set[str], trust_gz: bool):
    """Recompute Ochiai per component under the failing-test rule in force.

    Returns (scores, stats).  Rows for tests that GZoltar failed but Defects4J does
    not list as triggering are dropped entirely rather than counted as passing:
    they are broken tests, and calling them 'passing' would understate ep nowhere
    but would silently assert the bug does not affect them.
    """
    comps = read_spectra(d)
    tests = read_tests(d)
    matrix = read_matrix(d)
    if len(tests) != len(matrix):
        raise RuntimeError(f"tests.csv({len(tests)}) != matrix.txt({len(matrix)}) in {d}")

    ef = [0] * len(comps)
    ep = [0] * len(comps)
    n_fail = n_pass = n_dropped = 0
    dropped = []
    for (name, gz_outcome), (bits, flag) in zip(tests, matrix):
        gz_failed = (flag == "-") or (gz_outcome.upper() == "FAIL")
        if trust_gz:
            failed = gz_failed
        else:
            if gz_failed and name not in trigger:
                n_dropped += 1
                dropped.append(name)
                continue
            failed = name in trigger and gz_failed
        if failed:
            n_fail += 1
        else:
            n_pass += 1
        tgt = ef if failed else ep
        for i, b in enumerate(bits):
            if b:
                tgt[i] += 1

    scores = [(comps[i], ef[i], ep[i], ochiai(ef[i], ep[i], n_fail))
              for i in range(len(comps))]
    stats = dict(n_tests=len(tests), n_fail=n_fail, n_pass=n_pass,
                 n_dropped_broken=n_dropped, dropped_broken=dropped[:50])
    return scores, stats


# ------------------------------------------------- first-failing-test rescore

def score_first_fail(d: Path, first_test: str, trigger: set[str]):
    """Ochiai with the failing set restricted to ONE test: the LLM's evidence.

    The agent pipeline reconstructs coverage for a single test -- failed_tests[0]
    of <P>_test_def.json (run_main.py:70, fl_agent.py:407) -- so an SBFL baseline
    built from every trigger test would be scored on evidence the model never saw.

    Test partition:
      failing  exactly {first_test}
      passing  every test that actually passed
      dropped  the OTHER trigger tests, and any broken/flaky failure.  A trigger
               test is NOT passing, so folding it into ep would let a genuine
               failure push the faulty method DOWN the ranking.

    With one failing test Ochiai collapses to 1/sqrt(1+ep) for anything that test
    covers and 0 for everything else, so the ranking is just the failing test's
    slice ordered by how many passing tests share each method.
    """
    comps = read_spectra(d)
    tests = read_tests(d)
    matrix = read_matrix(d)
    if len(tests) != len(matrix):
        raise RuntimeError(f"tests.csv({len(tests)}) != matrix.txt({len(matrix)}) in {d}")

    ef = [0] * len(comps)
    ep = [0] * len(comps)
    n_fail = n_pass = 0
    dropped_other_trigger, dropped_broken = [], []
    for (name, gz_outcome), (bits, flag) in zip(tests, matrix):
        gz_failed = (flag == "-") or (gz_outcome.upper() == "FAIL")
        if name == first_test:
            if not gz_failed:
                raise RuntimeError(f"{first_test} did not fail under GZoltar in {d}")
            tgt, n_fail = ef, n_fail + 1
        elif gz_failed:
            (dropped_other_trigger if name in trigger else dropped_broken).append(name)
            continue
        else:
            tgt, n_pass = ep, n_pass + 1
        for i, b in enumerate(bits):
            if b:
                tgt[i] += 1

    scores = [(comps[i], ef[i], ep[i], ochiai(ef[i], ep[i], n_fail))
              for i in range(len(comps))]
    stats = dict(first_failing_test=first_test, n_fail=n_fail, n_pass=n_pass,
                 n_dropped_other_trigger=len(dropped_other_trigger),
                 n_dropped_broken=len(dropped_broken),
                 dropped_other_trigger=dropped_other_trigger[:50],
                 dropped_broken=dropped_broken[:50])
    return scores, stats


def rank_rows(rows: list[dict]) -> None:
    """Assign rank_* in place, ties taking the WORST rank (conservative)."""
    for key, rank_col in (("ochiai_max_line", "rank_max_line"),
                          ("ochiai_method", "rank_method")):
        order = sorted(rows, key=lambda r: (-r[key], r["method"]))
        i = 0
        while i < len(order):
            j = i
            while j < len(order) and order[j][key] == order[i][key]:
                j += 1
            for k in range(i, j):
                order[k][rank_col] = j
            i = j


def rescore_bug(project: str, bugdir: Path, first_tests: dict, topk: int) -> dict:
    bug = bugdir.name.split("-")[1][:-1]
    base = json.load(open(bugdir / "meta.json"))
    res = {"bug": bugdir.name, "project": project, "bug_id": int(bug),
           "mode": "first_failing_test", "formula": "ochiai", "gzoltar": "1.7.3"}
    if base.get("status") != "ok":
        res["status"] = f"base:{base.get('status')}"
        return res
    first = first_tests.get(bug)
    if not first:
        res["status"] = "no_first_failing_test"
        return res
    trigger = set(base.get("trigger_tests") or [])
    try:
        line_scores, stats = score_first_fail(bugdir / "sfl_line" / "sfl" / "txt",
                                              first, trigger)
        meth_scores, _ = score_first_fail(bugdir / "sfl_method" / "sfl" / "txt",
                                          first, trigger)
    except Exception as e:                                       # noqa: BLE001
        res["status"] = f"error:{type(e).__name__}:{e}"
        return res
    res.update(stats)

    per_max: dict[str, float] = {}
    per_n: dict[str, int] = {}
    with open(bugdir / "ochiai_lines_firstfail.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["component", "method", "line", "ef", "ep", "ochiai"])
        for comp, e, p_, sc in line_scores:
            mk, ln = comp_to_method(comp)
            w.writerow([comp, mk, ln, e, p_, f"{sc:.6f}"])
            if sc > per_max.get(mk, -1.0):
                per_max[mk] = sc
            per_n[mk] = per_n.get(mk, 0) + 1

    rows = []
    for comp, e, p_, sc in meth_scores:
        mk, decl = comp_to_method(comp)
        rows.append(dict(method=mk, outer_method=collapse_inner(mk), decl_line=decl,
                         ochiai_max_line=per_max.get(mk, 0.0), ochiai_method=sc,
                         ef_method=e, ep_method=p_, n_lines=per_n.get(mk, 0)))
    known = {r["method"] for r in rows}
    for mk, sc in per_max.items():
        if mk not in known:
            rows.append(dict(method=mk, outer_method=collapse_inner(mk), decl_line=None,
                             ochiai_max_line=sc, ochiai_method=0.0, ef_method=0,
                             ep_method=0, n_lines=per_n.get(mk, 0)))
    rank_rows(rows)
    rows.sort(key=lambda r: (-r["ochiai_max_line"], r["method"]))

    with open(bugdir / "ochiai_methods_firstfail.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["method", "outer_method", "decl_line",
                                           "ochiai_max_line", "ochiai_method",
                                           "ef_method", "ep_method", "n_lines",
                                           "rank_max_line", "rank_method"])
        w.writeheader()
        for r_ in rows:
            r_ = dict(r_)
            r_["ochiai_max_line"] = f"{r_['ochiai_max_line']:.6f}"
            r_["ochiai_method"] = f"{r_['ochiai_method']:.6f}"
            w.writerow(r_)

    # top-k suspect list, the shape the Stage-2 agent emits (ranked method names)
    nonzero = [r for r in rows if r["ochiai_max_line"] > 0]
    suspects = [dict(rank=i, method=r["method"], outer_method=r["outer_method"],
                     ochiai_max_line=round(r["ochiai_max_line"], 6),
                     ochiai_method=round(r["ochiai_method"], 6),
                     tied_rank_max_line=r["rank_max_line"])
                for i, r in enumerate(nonzero[:topk], 1)]
    with open(bugdir / f"top{topk}_suspects.json", "w") as fh:
        json.dump(suspects, fh, indent=2)

    res["n_methods"] = len(rows)
    res["n_nonzero"] = len(nonzero)
    res["suspects"] = [s["method"] for s in suspects]
    res["status"] = "ok"
    with open(bugdir / "meta_firstfail.json", "w") as fh:
        json.dump(res, fh, indent=2)
    return res


def rescore(project: str, topk: int) -> None:
    td = ROOT / "data" / "raw" / f"{project}_test_def.json"
    first_tests = {}
    for e in json.load(open(td)):
        ft = e.get("failed_tests") or []
        if ft:
            first_tests[str(e["bug_number"])] = ft[0].strip().replace("::", "#")
    pdir = OUT_ROOT / project
    counts: dict[str, int] = {}
    merged: dict[str, list] = {}
    for bugdir in sorted(pdir.glob("*b"), key=lambda p: int(p.name.split("-")[1][:-1])):
        r = rescore_bug(project, bugdir, first_tests, topk)
        counts[r["status"]] = counts.get(r["status"], 0) + 1
        top1 = (r.get("suspects") or ["-"])[0]
        print(f"{r['bug']:<12} {r['status']:<20} pass={r.get('n_pass','-'):>5} "
              f"nonzero={r.get('n_nonzero','-'):>4}  top1={top1}", flush=True)
        if r["status"] == "ok":
            with open(bugdir / "ochiai_methods_firstfail.csv") as fh:
                merged[f"{project}-{r['bug_id']}"] = [
                    dict(method=x["method"], outer_method=x["outer_method"],
                         ochiai_max_line=float(x["ochiai_max_line"]),
                         ochiai_method=float(x["ochiai_method"]),
                         rank_max_line=int(x["rank_max_line"]),
                         rank_method=int(x["rank_method"]))
                    for x in csv.DictReader(fh)]
    dest = OUT_ROOT / f"{project}_ochiai_methods_firstfail.json"
    with open(dest, "w") as fh:
        json.dump(merged, fh)
    print("\nstatus:", json.dumps(counts, indent=2))
    print("merged ->", dest)


# ---------------------------------------------------------------- per bug

def includes_pattern(bin_classes: Path) -> str:
    """Minimal set of package prefixes covering every class under bin_classes.

    Instrumenting '*' would pull in JUnit and every library on the test classpath;
    this keeps the agent on project code only.
    """
    pkgs = set()
    for p in bin_classes.rglob("*.class"):
        rel = p.relative_to(bin_classes).parent
        pkgs.add(".".join(rel.parts) if rel.parts else "")
    if "" in pkgs:
        return "*"
    minimal = {p for p in pkgs
               if not any(q != p and p.startswith(q + ".") for q in pkgs)}
    return ":".join(sorted(f"{p}.*" for p in minimal))


def report(work: Path, ser: Path, bin_classes: Path, cp_test: str, outdir: Path,
           granularity: str, log) -> bool:
    # The full test classpath, not just bin_classes: GZoltar's SpectrumReader
    # resolves every TEST class named in the .ser through a javassist ClassPool
    # built from -cp, and dies with NotFoundException if one is missing (Chart-1
    # on org.jfree.chart.util.junit.SerialUtilitiesTests).  buildLocation still
    # decides which classes get spectra, so this widens resolution only.
    cmd = ["java", "-cp", f"{bin_classes}:{cp_test}:{CLI_JAR}", "com.gzoltar.cli.Main",
           "faultLocalizationReport",
           "--buildLocation", str(bin_classes),
           "--granularity", granularity,
           "--inclPublicMethods", "--inclStaticConstructors",
           "--inclDeprecatedMethods",
           "--dataFile", str(ser),
           "--outputDirectory", str(outdir),
           "--family", "sfl", "--formula", "ochiai",
           "--metric", "entropy", "--formatter", "txt"]
    r = run(cmd, cwd=work, timeout=1800)
    log.write(f"\n### report {granularity}\n{r.stdout[-4000:]}")
    return r.returncode == 0 and (outdir / "sfl" / "txt" / "matrix.txt").exists()


def process_bug(project: str, bug: int, args) -> dict:
    tag = f"{project}-{bug}b"
    out = OUT_ROOT / project / tag
    if (out / "ochiai_methods.csv").exists() and not args.force:
        return {"bug": tag, "status": "cached"}
    out.mkdir(parents=True, exist_ok=True)
    work = WORK_ROOT / tag
    t0 = time.time()
    res = {"bug": tag, "project": project, "bug_id": bug,
           "gzoltar": "1.7.3", "formula": "ochiai",
           "failing_test_rule": "gzoltar" if args.trust_gzoltar_outcomes
                                else "defects4j_trigger_tests"}
    logf = out / "run.log"
    with open(logf, "w") as log:
        try:
            if work.exists():
                shutil.rmtree(work)
            work.parent.mkdir(parents=True, exist_ok=True)
            r = run([D4J, "checkout", "-p", project, "-v", f"{bug}b", "-w", str(work)],
                    timeout=1800)
            log.write(f"### checkout\n{r.stdout[-3000:]}")
            if r.returncode != 0:
                res["status"] = "checkout_failed"
                return res

            r = run([D4J, "compile"], cwd=work, timeout=3600)
            log.write(f"\n### compile\n{r.stdout[-3000:]}")
            if r.returncode != 0:
                res["status"] = "compile_failed"
                return res

            cp_test = d4j_export("cp.test", work)
            bin_classes = work / d4j_export("dir.bin.classes", work)
            bin_tests = work / d4j_export("dir.bin.tests", work)
            trig_raw = run([D4J, "export", "-p", "tests.trigger"], cwd=work, timeout=300).stdout
            trigger = {t.strip().replace("::", "#")
                       for t in trig_raw.splitlines()
                       if "::" in t and not t.startswith(("Warning", "ERROR"))}
            res["trigger_tests"] = sorted(trigger)
            if not bin_classes.is_dir() or not bin_tests.is_dir():
                res["status"] = "no_build_dirs"
                return res
            if not trigger:
                res["status"] = "no_trigger_tests"
                return res

            incl = includes_pattern(bin_classes)
            res["includes"] = incl
            tests_file = out / "tests.txt"
            r = run(["java", "-cp", f"{cp_test}:{CLI_JAR}", "com.gzoltar.cli.Main",
                     "listTestMethods", str(bin_tests),
                     "--outputFile", str(tests_file)], cwd=work, timeout=1800)
            log.write(f"\n### listTestMethods\n{r.stdout[-3000:]}")
            if not tests_file.exists() or not tests_file.stat().st_size:
                res["status"] = "no_tests_listed"
                return res
            res["n_tests_listed"] = sum(1 for _ in open(tests_file))

            ser = out / "gzoltar.ser"
            if ser.exists():
                ser.unlink()
            agent = (f"-javaagent:{AGENT_JAR}=destfile={ser},"
                     f"buildlocation={bin_classes},includes={incl},excludes=,"
                     f"inclnolocationclasses=false,output=file")
            r = run(["java", f"-Xmx{args.heap}", agent, "-cp",
                     f"{bin_classes}:{bin_tests}:{cp_test}:{CLI_JAR}",
                     "com.gzoltar.cli.Main", "runTestMethods",
                     "--testMethods", str(tests_file), "--collectCoverage"],
                    cwd=work, timeout=args.test_timeout)
            log.write(f"\n### runTestMethods (tail)\n{r.stdout[-6000:]}")
            if not ser.exists():
                res["status"] = "no_coverage_data"
                return res

            ok_l = report(work, ser, bin_classes, cp_test,
                          out / "sfl_line", "line", log)
            ok_m = report(work, ser, bin_classes, cp_test,
                          out / "sfl_method", "method", log)
            if not ok_l or not ok_m:
                res["status"] = "report_failed"
                return res

            line_dir = out / "sfl_line" / "sfl" / "txt"
            meth_dir = out / "sfl_method" / "sfl" / "txt"
            line_scores, line_stats = score_from_matrix(line_dir, trigger,
                                                        args.trust_gzoltar_outcomes)
            meth_scores, meth_stats = score_from_matrix(meth_dir, trigger,
                                                        args.trust_gzoltar_outcomes)
            res.update(line_stats)
            res["n_components_line"] = len(line_scores)
            res["n_components_method"] = len(meth_scores)
            if line_stats["n_fail"] == 0:
                res["status"] = "no_failing_coverage"
                return res

            # line-level table + max aggregation to methods
            per_method_max: dict[str, float] = {}
            per_method_lines: dict[str, int] = {}
            with open(out / "ochiai_lines.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["component", "method", "line", "ef", "ep", "ochiai"])
                for comp, e, p, s in line_scores:
                    mk, ln = comp_to_method(comp)
                    w.writerow([comp, mk, ln, e, p, f"{s:.6f}"])
                    if s > per_method_max.get(mk, -1.0):
                        per_method_max[mk] = s
                    per_method_lines[mk] = per_method_lines.get(mk, 0) + 1

            rows = []
            for comp, e, p, s in meth_scores:
                mk, decl = comp_to_method(comp)
                rows.append(dict(method=mk, outer_method=collapse_inner(mk),
                                 decl_line=decl,
                                 ochiai_max_line=per_method_max.get(mk, 0.0),
                                 ochiai_method=s, ef_method=e, ep_method=p,
                                 n_lines=per_method_lines.get(mk, 0)))
            # methods present only in the line spectra (defensive; normally empty)
            known = {r["method"] for r in rows}
            for mk, s in per_method_max.items():
                if mk not in known:
                    rows.append(dict(method=mk, outer_method=collapse_inner(mk),
                                     decl_line=None,
                                     ochiai_max_line=s, ochiai_method=0.0,
                                     ef_method=0, ep_method=0,
                                     n_lines=per_method_lines.get(mk, 0)))

            for key, rank_col in (("ochiai_max_line", "rank_max_line"),
                                  ("ochiai_method", "rank_method")):
                order = sorted(rows, key=lambda r: (-r[key], r["method"]))
                i = 0
                while i < len(order):
                    j = i
                    while j < len(order) and order[j][key] == order[i][key]:
                        j += 1
                    worst = j  # ties take the WORST rank, the conservative choice
                    for k in range(i, j):
                        order[k][rank_col] = worst
                    i = j

            rows.sort(key=lambda r: (-r["ochiai_max_line"], r["method"]))
            with open(out / "ochiai_methods.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["method", "outer_method", "decl_line",
                                                   "ochiai_max_line", "ochiai_method",
                                                   "ef_method", "ep_method", "n_lines",
                                                   "rank_max_line", "rank_method"])
                w.writeheader()
                for r_ in rows:
                    r_ = dict(r_)
                    r_["ochiai_max_line"] = f"{r_['ochiai_max_line']:.6f}"
                    r_["ochiai_method"] = f"{r_['ochiai_method']:.6f}"
                    w.writerow(r_)

            res["n_methods"] = len(rows)
            res["top_method"] = rows[0]["method"] if rows else None
            res["status"] = "ok"
            return res
        except subprocess.TimeoutExpired as e:
            res["status"] = f"timeout:{e.cmd[0] if e.cmd else '?'}"
            return res
        except Exception as e:                                  # noqa: BLE001
            log.write(f"\n### EXCEPTION\n{e!r}")
            res["status"] = f"error:{type(e).__name__}:{e}"
            return res
        finally:
            res["seconds"] = round(time.time() - t0, 1)
            with open(out / "meta.json", "w") as fh:
                json.dump(res, fh, indent=2)
            if not args.keep_workdir and work.exists():
                shutil.rmtree(work, ignore_errors=True)
            if not args.keep_ser and (out / "gzoltar.ser").exists():
                (out / "gzoltar.ser").unlink()


# ---------------------------------------------------------------- merge

def merge(project: str) -> Path | None:
    pdir = OUT_ROOT / project
    if not pdir.is_dir():
        return None
    merged: dict[str, list] = {}
    for meta_p in sorted(pdir.glob("*/meta.json")):
        meta = json.load(open(meta_p))
        if meta.get("status") != "ok":
            continue
        bug = f"{project}-{meta['bug_id']}"
        with open(meta_p.parent / "ochiai_methods.csv") as fh:
            merged[bug] = [
                dict(method=r["method"], outer_method=r["outer_method"],
                     ochiai_max_line=float(r["ochiai_max_line"]),
                     ochiai_method=float(r["ochiai_method"]),
                     rank_max_line=int(r["rank_max_line"]),
                     rank_method=int(r["rank_method"]))
                for r in csv.DictReader(fh)
            ]
    if not merged:
        return None
    dest = OUT_ROOT / f"{project}_ochiai_methods.json"
    with open(dest, "w") as fh:
        json.dump(merged, fh)
    return dest


# ---------------------------------------------------------------- main

def bugs_for(project: str, spec: str) -> list[int]:
    if spec:
        out = []
        for part in spec.split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-")
                out.extend(range(int(a), int(b) + 1))
            elif part:
                out.append(int(part))
        return out
    td = ROOT / "data" / "raw" / f"{project}_test_def.json"
    if td.exists():
        return sorted(int(e["bug_number"]) for e in json.load(open(td)))
    active = Path(os.environ.get("D4J_HOME", "/mnt/data/defects4j")) / \
        "framework" / "projects" / project / "active-bugs.csv"
    with open(active) as fh:
        return sorted(int(r["bug.id"]) for r in csv.DictReader(fh))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", action="store_true", help="fetch GZoltar and exit")
    ap.add_argument("--project", default="Lang")
    ap.add_argument("--bugs", default="",
                    help="e.g. '1,2,5-9'; default = every bug in "
                         "data/raw/<P>_test_def.json (the paper's instance set)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--heap", default="4g")
    ap.add_argument("--test-timeout", type=int, default=7200,
                    help="seconds for the instrumented suite run")
    ap.add_argument("--trust-gzoltar-outcomes", action="store_true",
                    help="treat every test GZoltar failed as a failing test "
                         "instead of only Defects4J trigger tests")
    ap.add_argument("--keep-workdir", action="store_true")
    ap.add_argument("--keep-ser", action="store_true",
                    help="keep gzoltar.ser (~20MB/bug) for re-reporting")
    ap.add_argument("--force", action="store_true", help="redo cached bugs")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--rescore-first-fail", action="store_true",
                    help="recompute Ochiai from the ALREADY-STORED spectra with "
                         "the failing set restricted to failed_tests[0] -- the "
                         "single test the LLM pipeline sees. Re-runs no tests.")
    ap.add_argument("--topk", type=int, default=5,
                    help="size of the emitted suspect list (default 5)")
    args = ap.parse_args()

    if args.setup:
        setup()
        return
    if args.merge_only:
        print("merged ->", merge(args.project))
        return
    if args.rescore_first_fail:
        rescore(args.project, args.topk)
        return
    if not CLI_JAR.exists():
        sys.exit("GZoltar missing -- run: python gzoltar_ochiai.py --setup")

    bugs = bugs_for(args.project, args.bugs)
    print(f"{args.project}: {len(bugs)} bugs, {args.workers} workers -> {OUT_ROOT}")
    done = 0
    counts: dict[str, int] = {}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_bug, args.project, b, args): b for b in bugs}
        for fut in cf.as_completed(futs):
            r = fut.result()
            done += 1
            counts[r["status"]] = counts.get(r["status"], 0) + 1
            print(f"[{done}/{len(bugs)}] {r['bug']:<12} {r['status']:<22} "
                  f"{r.get('seconds', 0):>7}s  fail={r.get('n_fail', '-')} "
                  f"methods={r.get('n_methods', '-')}", flush=True)
    print("\nstatus:", json.dumps(counts, indent=2))
    print("merged ->", merge(args.project))


if __name__ == "__main__":
    main()

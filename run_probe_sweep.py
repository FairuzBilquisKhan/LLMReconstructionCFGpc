#!/usr/bin/env python3
"""run_probe_sweep.py — per-mutant agent runs for ONE project x model, with
probe + trajectory recording enabled.

Not run_parallel.py, which loops all four projects in-process and cannot be
scoped to a single model/port.

Safety properties this driver has and the earlier ad-hoc one did not:

  PREFLIGHT      refuses to start unless the server answers /v1/models, so a
                 dead endpoint fails loudly instead of burning the job list.
  VALID RESUME   a job counts as done only if its log carries a terminal marker.
                 Logs from crashed/unreachable runs are deleted at startup and
                 re-run, instead of being silently skipped forever.
  CIRCUIT BREAK  if jobs start failing fast (server died mid-sweep), the whole
                 sweep aborts after --max-fast-fails instead of racing through
                 every remaining mutant writing garbage logs.

Ground truth is written to a SCRATCH COPY; data/output/*.json is never touched.

Usage:
    python run_probe_sweep.py --project Csv  --model navbench-gemma3-12b-sft \\
        --url http://localhost:8001/v1 --run 4 --workers 22

    # dry run: report what would be executed
    python run_probe_sweep.py --project Csv --model X --url ... --run 4 --check
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TERMINAL = ("SUCCESS!", "No method_coverage assembled")
UNREACHABLE = "server not reachable"


def server_ok(url: str) -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/models", timeout=10) as r:
            data = json.load(r)
        return True, ", ".join(m["id"] for m in data.get("data", []))
    except Exception as e:                                   # noqa: BLE001
        return False, str(e)


def log_is_valid(path: Path) -> bool:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return False
    if UNREACHABLE in text:
        return False
    return any(m in text for m in TERMINAL)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, choices=["Chart", "Cli", "Csv", "Lang", "Math"])
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--url", required=True, help="e.g. http://localhost:8001/v1")
    ap.add_argument("--run", required=True, help="run number (avoid collisions)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-fast-fails", type=int, default=10,
                    help="abort after this many consecutive <5s failures")
    ap.add_argument("--check", action="store_true", help="report and exit")
    args = ap.parse_args()

    proj, model = args.project, args.model
    short = "sft" if "navbench" in model else "base"
    logdir = Path(f"{proj}_results_probe_{short}")
    trajdir = Path(f"data/trajectories/probe_{short}")
    scratch = Path("data/output/_sweep_scratch")
    gt = scratch / f"gt_{proj}_{short}.json"
    callgraph = f"data/raw/{proj}-all_methods.json"

    ok, info = server_ok(args.url)
    if not ok:
        print(f"✗ server at {args.url} is not reachable: {info}", file=sys.stderr)
        return 2
    print(f"✓ {args.url} serving: {info}")
    if model not in info:
        print(f"⚠ '{model}' not in the served list — check --model", file=sys.stderr)

    for d in (logdir, trajdir, scratch):
        d.mkdir(parents=True, exist_ok=True)
    if not gt.exists():
        shutil.copy(f"data/output/{proj}_Method_Coverage.json", gt)

    # purge logs that are not genuinely complete, so they get re-run
    purged = 0
    for f in logdir.glob("*.txt"):
        if not log_is_valid(f):
            f.unlink()
            purged += 1
    if purged:
        print(f"  purged {purged} incomplete/failed log(s) — they will be re-run")

    base_env = os.environ.copy()
    base_env.update({
        "LLM_BASE_URL": args.url, "LLM_MODEL": model, "OPENAI_API_KEY": "not set",
        "GROUND_TRUTH_PATH": str(gt), "RUN_NUMBER": str(args.run),
        "TRAJECTORY_DIR": str(trajdir), "PROBE_MODE": "1",
    })

    jobs = []
    for entry in json.load(open(f"data/raw/{proj}_test_def.json")):
        td = entry.get("test_definitions") or ""
        if isinstance(td, list):
            td = td[0] if td else ""
        if not str(td).strip():
            continue
        env = dict(base_env)
        env["TEST_NAME"] = (entry.get("failed_tests") or [""])[0] or ""
        env["TEST_DEFINITION"] = str(td)
        env["PROJECT_NAME"] = entry.get("project_name")
        env["BUG_NUMBER"] = str(entry.get("bug_number"))
        for mid in entry.get("mutant_ids", []):
            log = logdir / (f"experiment_log_{mid.replace('|', '_')}"
                            f"_run{args.run}_{model.replace('/', '-')}.txt")
            if log.exists():                                  # validated above
                continue
            e = dict(env)
            e["MUTANT_IDS"] = mid
            jobs.append((mid, log, e))

    done_already = len(list(logdir.glob("*.txt")))
    print(f"{proj}/{short}: {len(jobs)} to run, {done_already} already complete, "
          f"workers={args.workers}")
    if args.check or not jobs:
        return 0

    state = {"fast_fails": 0, "abort": False, "done": 0}
    lock = threading.Lock()

    def run(job):
        mid, log, env = job
        with lock:
            if state["abort"]:
                return mid, "skipped"
        t0 = time.time()
        with open(log, "w") as fh:
            subprocess.run(["python3", "main.py", callgraph], stdout=fh,
                           stderr=subprocess.STDOUT, env=env, check=False)
        elapsed = time.time() - t0
        bad = elapsed < 5 and not log_is_valid(log)
        with lock:
            state["done"] += 1
            if bad:
                state["fast_fails"] += 1
                if state["fast_fails"] >= args.max_fast_fails and not state["abort"]:
                    state["abort"] = True
                    print(f"\n✗ ABORT: {state['fast_fails']} consecutive fast "
                          f"failures — the server is probably down.\n"
                          f"  Fix it, then re-run this exact command; completed "
                          f"work is kept and failures are re-tried.",
                          file=sys.stderr)
            else:
                state["fast_fails"] = 0
            if state["done"] % 25 == 0:
                print(f"  {proj}/{short} {state['done']}/{len(jobs)}", flush=True)
        if bad:
            log.unlink(missing_ok=True)          # never leave a poisoned log
        return mid, "ok" if not bad else "failed"

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(run, jobs))

    if state["abort"]:
        print(f"{proj}/{short} ABORTED after {state['done']} jobs", file=sys.stderr)
        return 1
    print(f"{proj}/{short} complete ({state['done']} jobs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
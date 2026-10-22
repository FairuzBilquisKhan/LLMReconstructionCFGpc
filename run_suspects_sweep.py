#!/usr/bin/env python3
"""run_suspects_sweep.py — fault-localization sweep on UNMUTATED buggy versions.

One job per real Defects4J bug. The agent runs the normal coverage loop with one
added input line (STACK TRACE, from the unmutated oracle) and, at the end, the
SUSPECTS_PROBE asks for the top-5 suspicious production methods. The coverage
system prompt is otherwise byte-identical to the frozen one.

Inputs joined per bug:
  stack trace + test  /home/cc/mutated_codes_unmut/<P>_All_Bugs_Merged_unmutated.json
  test definition     data/raw/<P>_test_def.json

The stack trace is trimmed to its first --trace-lines lines (default 15): the
exception + message + the frames that matter; the tail is JUnit/JDK plumbing.

Ground truth writes go to a scratch copy; data/output is never touched.

Usage (full sweep, both models):
    python run_suspects_sweep.py --project Lang --model navbench-gemma3-12b-sft \\
        --url http://localhost:8002/v1 --run 9 --workers 10
    python run_suspects_sweep.py --project Lang --model google/gemma-3-12b-it \\
        --url http://localhost:8001/v1 --run 9 --workers 10
    # ablation arm without the stack trace:  add --no-stack-trace
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

UNMUT_ORACLE = "/home/cc/mutated_codes_unmut/{p}_All_Bugs_Merged_unmutated.json"
TERMINAL = ("SUCCESS!", "No method_coverage assembled")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="Lang")
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--run", default="9")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--trace-lines", type=int, default=15)
    ap.add_argument("--no-stack-trace", action="store_true",
                    help="ablation arm: same runs, STACK_TRACE left empty")
    args = ap.parse_args()

    proj = args.project
    short = "sft" if "navbench" in args.model else "base"
    arm = f"{short}_nost" if args.no_stack_trace else short
    logdir = Path(f"{proj}_results_suspects_{arm}")
    trajdir = Path(f"data/trajectories/suspects_{arm}")
    scratch = Path("data/output/_sweep_scratch")
    gt = scratch / f"gt_suspects_{proj}_{arm}.json"
    for d in (logdir, trajdir, scratch):
        d.mkdir(parents=True, exist_ok=True)
    if not gt.exists():
        shutil.copy(f"data/output/{proj}_Method_Coverage.json", gt)

    # ---- stack trace + test per bug, from the unmutated oracle
    oracle = json.load(open(UNMUT_ORACLE.format(p=proj)))
    traces = {}
    for bug, entry in (oracle.get("bugs") or {}).items():
        for rec in entry.get("mutants") or []:
            st = (rec.get("stack_trace") or "").strip()
            if st:
                trimmed = "\n".join(st.splitlines()[:args.trace_lines])
                traces[str(bug)] = {"stack_trace": trimmed,
                                    "test_ran": rec.get("test_ran") or ""}
                break

    base_env = os.environ.copy()
    base_env.update({
        "LLM_BASE_URL": args.url, "LLM_MODEL": args.model,
        "OPENAI_API_KEY": "not set", "GROUND_TRUTH_PATH": str(gt),
        "RUN_NUMBER": str(args.run),
        "TRAJECTORY_DIR": str(trajdir), "SUSPECTS_PROBE": "1",
        "UNMUTATED": "1",
    })
    base_env.pop("PROBE_MODE", None)
    base_env.pop("FAILURE_PROBE", None)

    jobs, no_trace = [], []
    for e in json.load(open(f"data/raw/{proj}_test_def.json")):
        bug = str(e.get("bug_number"))
        td = e.get("test_definitions") or ""
        if isinstance(td, list):
            td = td[0] if td else ""
        if not str(td).strip():
            continue
        tr = traces.get(bug)
        if not tr:
            no_trace.append(bug)
            continue
        entry_id = f"{proj}-{bug}b"
        log = logdir / (f"experiment_log_{entry_id}_suspects_run{args.run}"
                        f"_{args.model.replace('/', '-')}.txt")
        if log.exists() and any(m in log.read_text(errors="replace") for m in TERMINAL):
            continue
        env = dict(base_env)
        env["TEST_NAME"] = (e.get("failed_tests") or [""])[0] or ""
        env["TEST_DEFINITION"] = str(td)
        env["PROJECT_NAME"] = e.get("project_name")
        env["BUG_NUMBER"] = bug
        env["ENTRY_ID"] = entry_id
        env["STACK_TRACE"] = "" if args.no_stack_trace else tr["stack_trace"]
        jobs.append((entry_id, log, env))

    print(f"{proj}/{arm}: {len(jobs)} bugs to run "
          f"({len(no_trace)} skipped, no stack trace: {','.join(no_trace[:8])})")
    if not jobs:
        return 0

    def run(job):
        entry_id, log, env = job
        with open(log, "w") as fh:
            subprocess.run(["python3", "main.py", f"data/raw/{proj}-all_methods.json"],
                           stdout=fh, stderr=subprocess.STDOUT, env=env, check=False)
        return entry_id

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for _ in ex.map(run, jobs):
            done += 1
            if done % 10 == 0:
                print(f"  {proj}/{arm} {done}/{len(jobs)}", flush=True)
    print(f"{proj}/{arm} complete ({done})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

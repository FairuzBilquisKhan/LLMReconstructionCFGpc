"""
run_parallel.py — parallel version of run_main.py.

Runs many project-bugs concurrently against one LLM server, bounded by
--workers. Each job is an independent `python3 main.py <callgraph>` subprocess
with exactly the same env contract run_main.py uses, so behaviour per job is
identical — only the scheduling changes.

Safe to parallelise: the one piece of shared mutable state is the ground-truth
file, and main.py._append_to_ground_truth guards its read-modify-write with an
flock. Per-mutant report files are uniquely named, so they don't collide.

Examples:
  # 6 unmutated Math projects at a time on the gemma server
  python run_parallel.py --unmutated --workers 6

  # a different model/server (run one of these per GPU, in its own terminal)
  python run_parallel.py --unmutated --workers 6 \
      --model Qwen/Qwen2.5-Coder-14B-Instruct --url http://localhost:8002/v1

  # mutated runs, one job PER MUTANT (best load balance — no big-project straggler)
  python run_parallel.py --per-mutant --workers 8

  # mutated runs, one job per project (main.py loops the project's mutants)
  python run_parallel.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# --- defaults mirror run_main.py; override the common ones on the CLI ---
DEFAULT_URL = "http://localhost:8001/v1"
DEFAULT_MODEL = "google/gemma-3-12b-it"
API_KEY = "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"
MAIN = "main.py"

for i in range(0,4):
    if i == 0:
        JSON_PATH = "data/raw/Lang_test_def.json"
        CALLGRAPH = "data/raw/Lang-all_methods_new.json"
        GT_SRC = Path("data/output/Lang_Method_Coverage.json")
        RESULTS_DIR = "Lang_results_overload_fix"
    elif i == 3:
        JSON_PATH = "data/raw/Csv_test_def.json"
        CALLGRAPH = "data/raw/Csv-all_methods_new.json"
        GT_SRC = Path("data/output/Csv_Method_Coverage.json")
        RESULTS_DIR = "Csv_results_overload_fix"
    elif i == 2:
        JSON_PATH = "data/raw/Cli_test_def.json"
        CALLGRAPH = "data/raw/Cli-all_methods_new.json"
        GT_SRC = Path("data/output/Cli_Method_Coverage.json")
        RESULTS_DIR = "Cli_results_overload_fix"
    elif i == 1:
        JSON_PATH = "data/raw/Chart_test_def.json"
        CALLGRAPH = "data/raw/Chart-all_methods_new.json"
        GT_SRC = Path("data/output/Chart_Method_Coverage.json")
        RESULTS_DIR = "Chart_results_overload_fix"
    else:
        JSON_PATH = "data/raw/Math_test_def.json"
        CALLGRAPH = "data/raw/Math-all_methods_new.json"
        GT_SRC = Path("data/output/Math_Method_Coverage.json")
        RESULTS_DIR = "Math_results_overload_fix"

    def _gt_done(gt_copy, run_key):
        """Normalised mutant_ids that already carry `run_key` in the GT json — used
        to resume per-mutant runs correctly regardless of how earlier runs were
        sliced (per-project vs per-mutant) or what their logs were named."""
        try:
            data = json.load(open(gt_copy))
        except Exception:
            return set()
        return {str(e.get("mutant_id", "")).replace("|", "_")
                for e in data if isinstance(e, dict)
                and isinstance(e.get(run_key), dict) and e[run_key]}


    def _next_run_number(gt_copy, model_name, unmutated):
        """Lowest run index NOT yet present in the GT copy for this model, so
        --repeat appends fresh runs instead of overwriting existing ones.
        Returns 0 when the GT copy has no runs (or can't be read).

        Unmutated keys are '<entry_id>_unmutated_<model>_run_<N>_method_coverage';
        mutated keys are '<model>_run_<N>_method_coverage'."""
        try:
            data = json.load(open(gt_copy))
        except Exception:
            return 0
        if unmutated:
            pat = re.compile(rf"_unmutated_{re.escape(model_name)}_run_(\d+)_method_coverage$")
        else:
            pat = re.compile(rf"^{re.escape(model_name)}_run_(\d+)_method_coverage$")
        mx = -1
        for e in data:
            if not isinstance(e, dict):
                continue
            for k in e:
                m = pat.search(k)
                if m:
                    mx = max(mx, int(m.group(1)))
        return mx + 1


    def _entry_env(entry, gt_copy):
        """Base env shared by every job of one test-definition entry."""
        test_def = next((u.get("code", "") for u in entry.get("test_definitions", [])), "")
        env = os.environ.copy()
        env["TEST_NAME"] = (entry.get("failed_tests") or [""])[0] or ""
        env["TEST_DEFINITION"] = test_def
        env["PROJECT_NAME"] = entry.get("project_name")
        env["BUG_NUMBER"] = str(entry.get("bug_number"))
        env["GROUND_TRUTH_PATH"] = str(gt_copy)
        return env, test_def


    def build_jobs(data, model_name, gt_copy, unmutated, per_mutant, run_number):
        """Return [(job_id, log_path, env), ...] still to run.

        Granularity:
        unmutated   -> one job per project (no mutation).
        per_mutant  -> one job per (project, mutant) — finest, best load balance.
        else        -> one job per project (main.py loops its mutants in-process).
        """
        jobs = []
        done = set()
        if per_mutant and not unmutated:
            done = _gt_done(gt_copy, f"{model_name}_run_{run_number}_method_coverage")

        for entry in data:
            entry_id = f"{entry.get('project_name')}-{entry.get('bug_number')}b"
            mutant_ids = entry.get("mutant_ids", [])
            env, test_def = _entry_env(entry, gt_copy)
            if not (test_def or "").strip():
                continue

            if unmutated:
                log_path = f"{RESULTS_DIR}/experiment_log_{entry_id}_unmutated_run{run_number}_{model_name}.txt"
                if Path(log_path).exists():
                    continue
                env["UNMUTATED"] = "1"
                env["ENTRY_ID"] = entry_id
                env["RUN_NUMBER"] = str(run_number)
                jobs.append((entry_id, log_path, env))

            elif per_mutant:
                for mid in mutant_ids:
                    norm = mid.replace("|", "_")
                    if norm in done:
                        print(f"  {norm} already in the GT json")
                        continue
                    log_path = f"{RESULTS_DIR}/experiment_log_{norm}_run{run_number}_{model_name}.txt"
                    '''if Path(log_path).exists():            # already attempted
                        continue'''
                    e = dict(env)
                    e["RUN_NUMBER"] = str(run_number)
                    e["MUTANT_IDS"] = mid
                    jobs.append((mid, log_path, e))

            else:
                if not mutant_ids:
                    continue
                log_path = f"{RESULTS_DIR}/experiment_log_{entry_id}_run{run_number}_{model_name}.txt"
                if Path(log_path).exists():
                    continue
                env["RUN_NUMBER"] = str(run_number)
                env["MUTANT_IDS"] = "\n".join(mutant_ids)
                jobs.append((entry_id, log_path, env))
        return jobs


    def run_job(job, callgraph):
        entry_id, log_path, env = job
        with open(log_path, "w") as log_file:
            proc = subprocess.run(
                ["python3", MAIN, callgraph],
                stdout=log_file, stderr=subprocess.STDOUT, env=env, check=False,
            )
        return entry_id, proc.returncode


    def main():
        ap = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("--workers", type=int, default=4,
                        help="max concurrent main.py subprocesses (default 4)")
        ap.add_argument("--unmutated", action="store_true")
        ap.add_argument("--per-mutant", action="store_true",
                        help="mutated mode: one job per mutant (not per project) for "
                            "fine load balancing; resumes via the GT json.")
        ap.add_argument("--run-number", type=int, default=None,
                        help="starting run index; GT key is <model>_run_<N>_method_coverage. "
                            "Omit to auto-append after the highest run already in the GT copy.")
        ap.add_argument("--repeat", type=int, default=1,
                        help="run the whole batch this many times, with consecutive run "
                            "numbers (e.g. --repeat 10 adds 10 new runs).")
        ap.add_argument("--full-method", action="store_true",
                        help="feed the LLM the whole method body (no CFG markers, no "
                            "tree-climber) instead of the CFG-annotated coverage task. "
                            "Tags the model slug '-fullbody' so it coexists with CFG runs.")
        ap.add_argument("--model", default=DEFAULT_MODEL)
        ap.add_argument("--url", default=DEFAULT_URL)
        ap.add_argument("--json", default=JSON_PATH, help="test-definitions JSON")
        ap.add_argument("--callgraph", default=CALLGRAPH)
        args = ap.parse_args()

        os.environ["LLM_BASE_URL"] = args.url
        os.environ["LLM_MODEL"] = args.model
        os.environ["OPENAI_API_KEY"] = API_KEY
        # Set on os.environ so every job inherits it via _entry_env's os.environ.copy().
        # Tag the model slug '-fullbody' so the GT copy, coverage keys, and resume
        # logic (_gt_done / _next_run_number) stay separate from CFG-annotated runs —
        # matching the '-fullbody' suffix main.py appends to its coverage key.
        if args.full_method:
            os.environ["FULL_METHOD_BODY"] = "1"
        model_name = args.model.replace("/", "-")
        if args.full_method:
            model_name = f"{model_name}-fullbody"

        Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
        gt_copy = GT_SRC.with_name(f"{GT_SRC.stem}_{model_name}.json")
        if not gt_copy.exists():
            shutil.copy2(GT_SRC, gt_copy)
            print(f"✓ Ground truth copy created: {gt_copy}")
        else:
            print(f"✓ Resuming into existing ground truth copy: {gt_copy}")

        data = json.load(open(args.json))
        per_mutant = args.per_mutant and not args.unmutated
        mode = "unmutated" if args.unmutated else ("mutated/per-mutant" if per_mutant else "mutated/per-project")

        repeat = max(1, args.repeat)
        start = (args.run_number if args.run_number is not None
                 else _next_run_number(gt_copy, model_name, args.unmutated))
        run_numbers = range(start, start + repeat)
        print(f"{mode} | {args.workers} workers | model {model_name} | {args.url}")
        print(f"runs {start}..{start + repeat - 1} ({repeat}x)")

        g_ok = g_fail = g_started = 0
        try:
            for run_number in run_numbers:
                jobs = build_jobs(data, model_name, gt_copy, args.unmutated, per_mutant, run_number)
                print(f"\n=== run {run_number} === {len(jobs)} {mode} jobs")
                if not jobs:
                    print("Nothing to do for this run (all logs already exist?).")
                    continue

                done = ok = fail = 0
                total = len(jobs)
                with ThreadPoolExecutor(max_workers=args.workers) as ex:
                    futs = {ex.submit(run_job, j, args.callgraph): j[0] for j in jobs}
                    for fut in as_completed(futs):
                        entry_id = futs[fut]
                        done += 1
                        try:
                            _, rc = fut.result()
                            status = "ok" if rc == 0 else f"rc={rc}"
                            ok += rc == 0
                            fail += rc != 0
                        except Exception as e:  # subprocess failed to even launch
                            status = f"ERR {e}"
                            fail += 1
                        print(f"[run {run_number}] [{done}/{total}] {entry_id}: {status}", flush=True)
                print(f"--- run {run_number} done: {ok} ok, {fail} failed, {total - done} not started.")
                g_ok += ok
                g_fail += fail
                g_started += done
        except KeyboardInterrupt:
            print("\n⚠ interrupted — letting in-flight jobs finish, not launching more.")

        print(f"\nAll runs done: {g_ok} ok, {g_fail} failed across {g_started} started jobs.")


    if __name__ == "__main__":
        main()

#!/usr/bin/env python3
"""generate_teacher_traces.py — run a teacher LLM over seed tasks and record the
full turn-by-turn conversation, including chain-of-thought, for distillation.

Consumes the manifest from build_seed_tasks.py, emits one JSONL record per
(task, sample) to data/finetune/teacher_traces.jsonl. Scoring and filtering are
NOT done here — filter_traces.py does that against the coverage oracle.

Why this wraps the existing graph instead of shelling out to main.py
--------------------------------------------------------------------
run_main.py drives main.py by string-replacing placeholders into main.py's own
source before executing it (plan.md Gotcha #8). That is fragile and can't return
anything but a file. main.py itself only reads env vars and calls build_graph(),
so we build the same graph in-process and pass state directly. The teacher and
the students therefore see an identical tool interface and prompt structure —
which is the point: distilled traces must be in the student's own format.

Two wrappers are layered on the stock nodes, and neither modifies graph_nodes.py:

  build_prompt  -> appends TEACHER_REASONING_SUFFIX to the system message.
                   SYSTEM_PROMPT / FULL_METHOD_SYSTEM_PROMPT are frozen (they
                   define published results), so the suffix is composed onto a
                   *copy* of the message at runtime.

  llm_call      -> records (messages_sent, response) for every iteration.
                   build_prompt_node rebuilds state['messages'] from scratch each
                   turn and embeds history as user-prompt text, so assistant turns
                   exist nowhere afterwards. Recording here is the only way to
                   recover the reasoning we came for.

Sampling
--------
k samples per task at a raised temperature (the pipeline default of 0.2 is far
too deterministic to give rejection sampling anything to choose between). Best-of-k
selection happens in filter_traces.py, not here — this script keeps every sample.

Parallelism
-----------
Sequential by default. The graph's thread-safety is unverified and run_parallel.py
deliberately parallelises by subprocess rather than threads, so this follows that
precedent: use --shard to split work across independently launched processes.

    python finetune/generate_teacher_traces.py --shard 0/4 &
    python finetune/generate_teacher_traces.py --shard 1/4 &

Usage:
  # Stage 0 gate: 100 stratified tasks, 1 sample each, before committing to a sweep
  python finetune/generate_teacher_traces.py --limit 100 --samples 1

  # full sweep
  python finetune/generate_teacher_traces.py --samples 4 --temperature 0.8

  # point at the teacher server (or export these beforehand)
  python finetune/generate_teacher_traces.py --base-url http://localhost:8005/v1 \
      --model Qwen/QwQ-32B
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
# Root modules are flat and import each other directly (`from state import ...`),
# so the repo root has to be importable before graph_nodes is touched.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# Appended to the frozen system prompt for teacher runs only. Written to fit the
# existing turn protocol rather than fight it: tool-call turns still end at the
# tool call, and the COVERAGE block format is explicitly left alone.
TEACHER_REASONING_SUFFIX = """

============================================================
ADDITIONAL REQUIREMENT FOR THIS RUN: SHOW YOUR REASONING
============================================================
Immediately before every COVERAGE block, emit a <reasoning> ... </reasoning>
section explaining in prose how you determined that method's execution:

  - which concrete argument values reach this method, and from where;
  - for each [CONDITION] marker, which way the branch goes and why — state the
    operand values you are reasoning over, not just the outcome;
  - which markers therefore execute, and how many times;
  - any callee whose return value you needed, and what you concluded it returns.

Rules:
  - The <reasoning> block goes BEFORE the 'COVERAGE:' line, never after.
  - Reason from the concrete test arguments, not from what the code could do in
    general. If a branch is not taken, say so explicitly and say why.
  - Do NOT emit a <reasoning> block on a turn that only makes a tool call. Those
    turns still end immediately after the tool call line.
  - The COVERAGE block format is unchanged. Do not alter it.
"""


class TurnRecorder:
    """Collects (messages_sent, response) for each LLM call of one run."""

    def __init__(self) -> None:
        self.turns: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.turns = []

    def record(self, messages: list[dict], response: str) -> None:
        system = ""
        user = ""
        for msg in messages:
            if msg.get("role") == "system" and not system:
                system = msg.get("content", "")
            elif msg.get("role") == "user":
                user = msg.get("content", "")
        self.turns.append(
            {"iteration": len(self.turns) + 1, "system": system, "user": user, "assistant": response}
        )


def build_teacher_graph(recorder: TurnRecorder, add_reasoning: bool):
    """Rebuild the stock graph with build_prompt and llm_call wrapped.

    Mirrors graph_nodes.build_graph() exactly; only the two nodes differ.
    """
    import graph_nodes as gn
    from langgraph.graph import StateGraph, END
    from state import AnalysisState

    def build_prompt(state):
        state = gn.build_prompt_node(state)
        if add_reasoning:
            messages = state.get("messages") or []
            if messages and messages[0].get("role") == "system":
                # Copy rather than mutate: the base prompt text is frozen.
                messages[0] = {
                    **messages[0],
                    "content": messages[0]["content"] + TEACHER_REASONING_SUFFIX,
                }
                state["messages"] = messages
        return state

    def llm_call(state):
        sent = [dict(m) for m in (state.get("messages") or [])]
        state = gn.llm_call_node(state)
        recorder.record(sent, state.get("llm_response", ""))
        return state

    workflow = StateGraph(AnalysisState)
    workflow.add_node("initialize", gn.initialize_node)
    workflow.add_node("build_prompt", build_prompt)
    workflow.add_node("llm_call", llm_call)
    workflow.add_node("parse_response", gn.parse_response_node)
    workflow.add_node("execute_tools", gn.execute_tools_node)
    workflow.add_node("check_completion", gn.check_completion_node)
    workflow.add_node("generate_report", gn.generate_report_node)

    workflow.set_entry_point("initialize")
    workflow.add_edge("initialize", "build_prompt")
    workflow.add_edge("build_prompt", "llm_call")
    workflow.add_edge("llm_call", "parse_response")
    workflow.add_edge("parse_response", "execute_tools")
    workflow.add_edge("execute_tools", "check_completion")
    workflow.add_conditional_edges(
        "check_completion",
        gn.should_continue,
        {"continue": "build_prompt", "complete": "generate_report"},
    )
    workflow.add_edge("generate_report", END)
    return workflow.compile()


def make_initial_state(task: dict, run_dir: Path, max_iterations: int) -> dict:
    """Build the state main.py would have built for one mutant."""
    callgraph_json = REPO_ROOT / "data" / "raw" / f"{task['project']}-all_methods.json"
    bug_number = task["bug_version"].split("-", 1)[1]
    return {
        "callgraph_json": str(callgraph_json),
        "output_dir": str(run_dir),
        "max_iterations": max_iterations,
        "mutation_id": task["mutant_id"],
        # graph_nodes.py:533 WRITES this path. Keep it inside the run directory so
        # a teacher sweep never clobbers the repo-root mutation_ids.txt scratch file.
        "mutation_ids_path": str(run_dir / "mutation_ids.txt"),
        "mutation_coverage_path": str(run_dir / "mutated_method_coverage.jsonl"),
        "test_name": task["failing_test"],
        "test_definition": task["test_definition"],
        "project_name": task["project"],
        "bug_number": bug_number,
        "full_method_body": False,
        "callgraph": {},
        "iteration": 0,
        "current_understanding": "",
        "llm_response": "",
        "lines_to_execute": [],
        "method_coverage": {},
        "needs_line_coverage": False,
        "tool_requests": [],
        "tool_history": [],
        "pending_methods": [],
        "messages": [],
        "method_return_values": {},
        "done": False,
        "error": "",
    }


def run_one(task: dict, sample_idx: int, graph, recorder: TurnRecorder, args) -> dict:
    """Run a single (task, sample) and return its trace record."""
    run_dir = args.work_dir / task["project"] / f"{task['mutant_id'].replace('|', '_')}__s{sample_idx}"
    run_dir.mkdir(parents=True, exist_ok=True)

    recorder.reset()
    state = make_initial_state(task, run_dir, args.max_iterations)

    started = time.time()
    error = ""
    final: dict = {}
    try:
        if args.quiet:
            # The nodes print the entire prompt and response every iteration; keep
            # that out of the console but preserve it on disk for debugging.
            with (run_dir / "stdout.log").open("w", encoding="utf-8") as log:
                with redirect_stdout(log):
                    final = graph.invoke(state)
        else:
            final = graph.invoke(state)
    except KeyboardInterrupt:
        raise
    except SystemExit as exc:
        # covTask.fetch_cfg calls sys.exit(1) when the tree-climber server is
        # unreachable or fails to parse. That is a BaseException, so without this
        # branch a single CFG hiccup would tear down an entire multi-hour sweep
        # instead of failing one task.
        error = f"SystemExit({exc.code}) — likely tree-climber CFG failure"
        (run_dir / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        (run_dir / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")

    return {
        "project": task["project"],
        "bug_version": task["bug_version"],
        "mutant_id": task["mutant_id"],
        "failing_test": task["failing_test"],
        "split": task.get("split"),
        "sample_idx": sample_idx,
        "teacher_model": os.environ.get("LLM_MODEL", ""),
        "temperature": float(os.environ.get("LLM_TEMPERATURE", "0")),
        "reasoning_requested": not args.no_reasoning,
        "elapsed_sec": round(time.time() - started, 1),
        "iterations": len(recorder.turns),
        "error": error or final.get("error", ""),
        "num_gt_methods": task.get("num_gt_methods"),
        # The prediction. Scored against the oracle by filter_traces.py.
        "predicted_method_coverage": final.get("method_coverage") or {},
        "method_return_values": final.get("method_return_values") or {},
        "turns": recorder.turns,
    }


def select_tasks(manifest: dict, args) -> list[dict]:
    tasks = [t for t in manifest["tasks"] if t.get("split") in args.splits]

    if args.projects:
        tasks = [t for t in tasks if t["project"] in args.projects]

    if args.limit and args.limit < len(tasks):
        # Stratify by project so a Stage 0 sample isn't dominated by whichever
        # project happens to have the most mutants.
        by_project: dict[str, list[dict]] = defaultdict(list)
        for t in tasks:
            by_project[t["project"]].append(t)
        rng = random.Random(args.sample_seed)
        for group in by_project.values():
            rng.shuffle(group)
        picked: list[dict] = []
        projects = sorted(by_project)
        i = 0
        while len(picked) < args.limit and any(by_project[p] for p in projects):
            group = by_project[projects[i % len(projects)]]
            if group:
                picked.append(group.pop())
            i += 1
        tasks = picked

    tasks.sort(key=lambda t: (t["project"], t["mutant_id"]))

    if args.shard:
        idx, total = args.shard
        tasks = [t for n, t in enumerate(tasks) if n % total == idx]

    return tasks


def load_done_keys(path: Path) -> set[tuple[str, int]]:
    """Read already-completed (mutant_id, sample_idx) pairs so runs can resume."""
    done: set[tuple[str, int]] = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # tolerate a torn final line from an interrupted run
            if rec.get("mutant_id") is not None:
                done.add((rec["mutant_id"], rec.get("sample_idx", 0)))
    return done


def preflight_cfg_server() -> str | None:
    """Confirm the tree-climber CFG server is up. Returns its URL, or None.

    callgraph_tools.py calls covTask.fetch_cfg(code, covTask.DEFAULT_SERVER), so
    the URL is whatever covTask hardcodes — there is no env override. Read it from
    the module rather than duplicating the constant here, so this check can't drift
    away from what the pipeline actually dials.
    """
    import importlib.util

    import requests

    covtask_path = REPO_ROOT / "covTask.py"
    try:
        spec = importlib.util.spec_from_file_location("covTask_preflight", covtask_path)
        covtask = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(covtask)
        server = covtask.DEFAULT_SERVER
    except Exception as exc:
        print(f"\nCould not read the CFG server URL from {covtask_path}: {exc}", file=sys.stderr)
        return None

    try:
        resp = requests.post(
            f"{server.rstrip('/')}/parse",
            json={"source_code": "class A { void m() { int x = 1; } }", "language": "java"},
            timeout=10,
        )
        if resp.status_code < 500 and (resp.json() or {}).get("success"):
            return server
        print(f"\nCFG server at {server} responded but could not parse a trivial Java "
              f"method (HTTP {resp.status_code}).", file=sys.stderr)
    except Exception:
        print(
            f"\nCFG server unreachable at {server}. Every CFG-guided task needs it.\n"
            "Start tree-climber, e.g.:\n"
            "  uv run -m uvicorn tree_climber.viz.app:app --host 0.0.0.0 --port 8010",
            file=sys.stderr,
        )
    return None


def parse_shard(value: str) -> tuple[int, int]:
    try:
        idx_s, total_s = value.split("/")
        idx, total = int(idx_s), int(total_s)
    except ValueError:
        raise argparse.ArgumentTypeError("shard must look like 0/4")
    if total < 1 or not 0 <= idx < total:
        raise argparse.ArgumentTypeError(f"invalid shard {value}")
    return idx, total


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", type=Path,
                    default=REPO_ROOT / "data" / "finetune" / "seed_tasks.json")
    ap.add_argument("--output", type=Path,
                    default=REPO_ROOT / "data" / "finetune" / "teacher_traces.jsonl")
    ap.add_argument("--work-dir", type=Path,
                    default=REPO_ROOT / "data" / "finetune" / "teacher_runs",
                    help="per-run scratch (reports, stdout logs)")
    ap.add_argument("--splits", nargs="+", default=["train", "validation"],
                    help="manifest splits to run (default: train validation)")
    ap.add_argument("--projects", nargs="*", default=None)
    ap.add_argument("--samples", type=int, default=4, help="k samples per task")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap task count, stratified by project (use for the Stage 0 gate)")
    ap.add_argument("--sample-seed", type=int, default=42)
    ap.add_argument("--shard", type=parse_shard, default=None, metavar="i/n")
    ap.add_argument("--max-iterations", type=int, default=15,
                    help="matches the paper's per-task iteration budget")
    ap.add_argument("--temperature", type=float, default=0.8,
                    help="raised from the pipeline default of 0.2 so k samples differ")
    ap.add_argument("--base-url", default=None, help="sets LLM_BASE_URL")
    ap.add_argument("--model", default=None, help="sets LLM_MODEL")
    ap.add_argument("--max-tokens", type=int, default=None, help="sets LLM_MAX_TOKENS")
    ap.add_argument("--no-reasoning", action="store_true",
                    help="omit the reasoning suffix (ablation / format baseline)")
    ap.add_argument("--quiet", action="store_true",
                    help="send per-iteration node output to a log file instead of the console")
    ap.add_argument("--overwrite", action="store_true",
                    help="ignore existing output and start fresh instead of resuming")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would run, call no model")
    args = ap.parse_args()

    if not args.manifest.exists():
        print(f"Manifest not found: {args.manifest}\n"
              f"Run finetune/build_seed_tasks.py first.", file=sys.stderr)
        return 2
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    # Client configuration is env-driven: llm_call_node constructs MLXClient() with
    # no arguments, so these must be set before the graph runs.
    if args.base_url:
        os.environ["LLM_BASE_URL"] = args.base_url
    if args.model:
        os.environ["LLM_MODEL"] = args.model
    if args.max_tokens:
        os.environ["LLM_MAX_TOKENS"] = str(args.max_tokens)
    os.environ["LLM_TEMPERATURE"] = str(args.temperature)

    tasks = select_tasks(manifest, args)
    if not tasks:
        print("No tasks selected.", file=sys.stderr)
        return 2

    total_runs = len(tasks) * args.samples
    print(f"  manifest    {args.manifest}")
    print(f"  tasks       {len(tasks)}  x {args.samples} samples = {total_runs} runs")
    print(f"  teacher     {os.environ.get('LLM_MODEL', '(unset)')} @ "
          f"{os.environ.get('LLM_BASE_URL', '(unset)')}")
    print(f"  temperature {args.temperature}   reasoning: {not args.no_reasoning}")
    if args.shard:
        print(f"  shard       {args.shard[0]}/{args.shard[1]}")

    if args.dry_run:
        by_project = defaultdict(int)
        for t in tasks:
            by_project[t["project"]] += 1
            print(f"    {t['project']:<12} {t['mutant_id']}")
        print(f"\n  per project: {dict(by_project)}")
        return 0

    from llm_client import MLXClient

    if not MLXClient().test_connection():
        print(f"\nTeacher server unreachable at {os.environ.get('LLM_BASE_URL')}. "
              f"Start it, or pass --base-url.", file=sys.stderr)
        return 2

    # Every CFG-guided task goes through tree-climber. If it is down, all runs fail,
    # so check once here rather than discovering it a thousand failed tasks later.
    cfg_server = preflight_cfg_server()
    if cfg_server is None:
        return 2
    print(f"  cfg server  {cfg_server}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    if args.overwrite and args.output.exists():
        args.output.unlink()
    done = set() if args.overwrite else load_done_keys(args.output)
    if done:
        print(f"  resuming    {len(done)} runs already recorded")

    recorder = TurnRecorder()
    graph = build_teacher_graph(recorder, add_reasoning=not args.no_reasoning)

    completed = failed = skipped = 0
    started = time.time()
    try:
        with args.output.open("a", encoding="utf-8") as out:
            for t_idx, task in enumerate(tasks, 1):
                for sample_idx in range(args.samples):
                    if (task["mutant_id"], sample_idx) in done:
                        skipped += 1
                        continue
                    label = f"[{t_idx}/{len(tasks)}] {task['mutant_id']} s{sample_idx}"
                    print(f"  {label} ...", flush=True)

                    record = run_one(task, sample_idx, graph, recorder, args)
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()  # a long sweep must survive being killed

                    if record["error"]:
                        failed += 1
                        print(f"    error: {record['error'][:120]}")
                    else:
                        completed += 1
                        print(f"    {len(record['predicted_method_coverage'])} methods, "
                              f"{record['iterations']} iters, {record['elapsed_sec']}s")
    except KeyboardInterrupt:
        print("\n  interrupted — completed runs are already written; "
              "rerun the same command to resume", file=sys.stderr)
        return 130

    elapsed = time.time() - started
    print(f"\n  completed {completed}, failed {failed}, skipped {skipped} "
          f"in {elapsed / 60:.1f} min")
    print(f"  wrote {args.output}")
    if completed:
        print(f"\n  next: score these against the oracle with finetune/filter_traces.py")
    return 0 if completed or skipped else 1


if __name__ == "__main__":
    sys.exit(main())

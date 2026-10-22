#!/usr/bin/env python3
"""
Apache Commons Math3 Execution Path Analyzer with LangGraph

A graph-based orchestrator using LangGraph to analyze test suites and callgraph
to determine execution paths in the Apache Commons Math3 project.
"""

import os
import sys
import re
import fcntl
from typing import List, Optional
from pathlib import Path

import json

from graph_nodes import build_graph
from callgraph_tools import load_callgraph

# LangSmith tracing (optional - only if LANGCHAIN_API_KEY is set)
LANGSMITH_ENABLED = False
langsmith_client = None

if os.environ.get("LANGCHAIN_API_KEY"):
    try:
        from langsmith import Client, traceable

        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = os.environ.get("LANGCHAIN_PROJECT", "Apache-Math3-Analysis")

        langsmith_client = Client()
        LANGSMITH_ENABLED = True
        print("✓ LangSmith tracing enabled")
        print(f"  Project: {os.environ['LANGCHAIN_PROJECT']}")
        print(f"  Dashboard: https://smith.langchain.com/projects")
    except ImportError:
        print("⚠️  langsmith package not found - install with: pip install langsmith")
        print("ℹ️  LangSmith tracing disabled")
    except Exception as e:
        print(f"⚠️  LangSmith initialization failed: {e}")
        print("ℹ️  LangSmith tracing disabled")
else:
    print("ℹ️  LangSmith tracing disabled (set LANGCHAIN_API_KEY to enable)")


# ============================================================
# GROUND TRUTH APPENDING
# ============================================================

def _append_to_ground_truth(
    ground_truth_path: str,
    match_id: Optional[str],
    key: str,
    coverage: dict,
) -> None:
    """Write `coverage` under `key` on the ground-truth entry whose mutant_id
    matches `match_id`.

    `match_id` uses underscores where the ground truth may use pipes
    (e.g. "Lang-8_311_326_343" vs "Lang-8_311|326|343"), so both sides are
    normalised to underscores before comparing. For an unmutated run, `match_id`
    is the entry id (e.g. "Lang-50b") — add that ground-truth entry manually.

    The read-modify-write is guarded by an exclusive flock on a sibling
    '<path>.lock', so parallel runs (run_parallel.py) appending to the same
    ground-truth file never lose each other's writes.
    """
    gt_path = Path(ground_truth_path)
    lock_path = gt_path.with_suffix(gt_path.suffix + ".lock")
    with open(lock_path, "w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            try:
                gt_data = json.loads(gt_path.read_text(encoding='utf-8'))
            except Exception as e:
                print(f"⚠ Could not load ground truth: {e}")
                return

            match_norm = (match_id or "").replace("|", "_")
            matched = False
            for entry in gt_data:
                if entry.get("mutant_id", "").replace("|", "_") == match_norm:
                    entry[key] = coverage
                    matched = True
                    break

            if not matched:
                print(f"⚠ mutant_id '{match_id}' not found in ground truth — skipping write.")
                return

            gt_path.write_text(json.dumps(gt_data, indent=2, ensure_ascii=False), encoding='utf-8')
            print(f"✓ Appended '{key}' to ground truth for '{match_id}'")
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)


# ============================================================
# MAIN
# ============================================================

def main():
    """Main entry point"""
    import sys
    
    print("Apache Math3 Execution Path Analyzer (LangGraph)")
    print("="*60)

    # Parse command line arguments
    if len(sys.argv) < 2:
        print("\nUsage: python3 main.py <callgraph_json>")
        print("\nExample:")
        print("  python3 main.py 'data/raw/callgraph.json'")
        print("\nArguments:")
        print("  callgraph_json: Path to the callgraph JSON file")
        print("\n")
        sys.exit(1)
    
    callgraph_json = sys.argv[1]
    if not Path(callgraph_json).exists() and len(sys.argv) > 2:
        candidate = sys.argv[2]
        if Path(candidate).exists():
            print("⚠️  First argument is not a valid path; using second argument as callgraph JSON.")
            callgraph_json = candidate
    
    # Derive output directory from callgraph path
    # e.g., callgraph2.json -> reconstructions2
    import re
    match = re.search(r'callgraph(\d*)', callgraph_json)
    suffix = match.group(1) if match else ''
    output_dir = f"data/outputs/reconstructions{suffix}"
    
    print(f"\nConfiguration:")
    print(f"  Callgraph: {callgraph_json}")
    print(f"  Output dir: {output_dir}")
    print(f"  LLM URL:   {os.environ.get('LLM_BASE_URL', 'http://localhost:8000/v1 (default)')}")
    print(f"  LLM Model: {os.environ.get('LLM_MODEL', 'google/gemma-3-12b-it (default)')}")
    print(f"  API Key:   {'set' if os.environ.get('OPENAI_API_KEY') or os.environ.get('LLM_API_KEY') else 'not set'}")
    print(f"  Method input: {'whole method body (no CFG markers)' if os.environ.get('FULL_METHOD_BODY') == '1' else 'CFG-annotated coverage task'}")
    print("="*60)

    mutation_ids_path = str(Path("mutation_ids.txt"))
    mutation_coverage_path = str(Path("data/outputs/mutated_method_coverage.jsonl"))

    # Test / bug metadata passed from run_main.py via env vars.
    # Defaults to empty strings so main.py still runs standalone for debugging.
    test_name = os.environ.get("TEST_NAME", "")
    test_definition = os.environ.get("TEST_DEFINITION", "")
    project_name = os.environ.get("PROJECT_NAME", "")
    bug_number = os.environ.get("BUG_NUMBER", "")

    # Whole-method mode: feed the LLM the full method body (no CFG markers, no
    # tree-climber) instead of the CFG-annotated coverage task. Ablation baseline.
    full_method_body = os.environ.get("FULL_METHOD_BODY") == "1"

    # Unmutated mode: analyse the buggy version's ORIGINAL methods (no mutation
    # applied), keyed under "{entry_id}_unmutated_{model}".
    unmutated = os.environ.get("UNMUTATED") == "1"
    entry_id = os.environ.get("ENTRY_ID", "")
    if not entry_id and project_name and bug_number:
        entry_id = f"{project_name}-{bug_number}b"

    # Mutation IDs: use the list passed by run_main.py (preserves JSON order) when
    # available; fall back to discovering them from the callgraph when running standalone.
    if unmutated:
        # A version-tagged id that no real mutation owns: it resolves the right
        # callgraph version (e.g. "Lang-50") while applying NO mutation, so the
        # LLM analyses the original buggy methods.
        version = f"{project_name}-{bug_number}"
        mutation_ids: List[Optional[str]] = [f"{version}_unmutated"]
    else:
        mutant_ids_env = os.environ.get("MUTANT_IDS", "")
        if mutant_ids_env.strip():
            mutation_ids = [m for m in mutant_ids_env.splitlines() if m.strip()]
        else:
            callgraph_metadata = load_callgraph(callgraph_json)
            mutation_ids = callgraph_metadata.get("mutation_ids", [])
            if mutation_ids and project_name and bug_number:
                bug_prefix = f"{project_name}-{bug_number}_"
                filtered = [mid for mid in mutation_ids if mid.startswith(bug_prefix)]
                if filtered:
                    mutation_ids = filtered
            if mutation_ids:
                Path(mutation_ids_path).write_text("\n".join(mutation_ids) + "\n", encoding='utf-8')

        if not mutation_ids:
            mutation_ids = [None]

    # Build and run graph
    try:
        graph = build_graph()

        for mutation_id in mutation_ids:
            print("\n🚀 Starting graph execution...")
            if mutation_id:
                print(f"Mutation ID: {mutation_id}")

            # Configuration
            initial_state: AnalysisState = {
                "callgraph_json": callgraph_json,
                "output_dir": output_dir,
                "max_iterations": 25,
                "mutation_id": mutation_id,
                "mutation_ids_path": mutation_ids_path,
                "mutation_coverage_path": mutation_coverage_path,
                "test_name": test_name,
                "test_definition": test_definition,
                "stack_trace": os.environ.get("STACK_TRACE", ""),
                "project_name": project_name,
                "bug_number": bug_number,
                "full_method_body": full_method_body,

                # Will be populated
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
                "error": ""
            }

            if LANGSMITH_ENABLED and langsmith_client:
                from langsmith.run_helpers import traceable

                @traceable(name="Apache-Math3-Analysis-Run", run_type="chain")
                def traced_invoke(state):
                    return graph.invoke(state)

                print("📊 LangSmith: Creating trace...")
                final_state = traced_invoke(initial_state)
            else:
                final_state = graph.invoke(initial_state)

            print("✓ Graph.invoke() returned successfully")

            # Append LLM output to ground truth if env vars are set
            ground_truth_path = os.environ.get("GROUND_TRUTH_PATH")
            run_number_str = os.environ.get("RUN_NUMBER")
            llm_model = os.environ.get("LLM_MODEL", "unknown").replace("/", "-")
            # Tag whole-method runs so their coverage keys never overwrite the
            # CFG-annotated runs of the same model in the shared ground-truth file.
            if full_method_body:
                llm_model = f"{llm_model}-fullbody"
            if ground_truth_path and (unmutated or run_number_str):
                coverage = final_state.get("method_coverage") or {}
                if coverage:
                    run_number = int(run_number_str) if run_number_str else 0
                    if unmutated:
                        # Parallel to the mutated key, but per-entry and run-tagged so
                        # multiple unmutated runs coexist instead of overwriting:
                        # "{entry_id}_unmutated_{model}_run_{N}_method_coverage".
                        key = f"{entry_id}_unmutated_{llm_model}_run_{run_number}_method_coverage"
                        match_id = entry_id
                    else:
                        key = f"{llm_model}_run_{run_number}_method_coverage"
                        match_id = mutation_id
                    _append_to_ground_truth(ground_truth_path, match_id, key, coverage)
                else:
                    print("⚠ No method_coverage assembled — nothing written to ground truth.")

            # Print results
            if final_state.get("error"):
                print(f"\n✗ Analysis failed: {final_state['error']}")
            else:
                print("\n" + "="*60)
                print("SUCCESS!")
                print("="*60)
                if final_state.get("lines_to_execute"):
                    print("\nIdentified execution path:")
                    for line in final_state["lines_to_execute"][:10]:
                        print(f"  - {line}")
                if final_state.get('report_path'):
                    print(f"\nFull report: {final_state.get('report_path')}")

        print("\n✓ Main() completing - exiting normally")

    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user (Ctrl+C)")
        import sys
        sys.exit(130)
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        import sys
        sys.exit(1)


if __name__ == "__main__":
    main()

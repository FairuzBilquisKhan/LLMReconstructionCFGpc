import json
import shutil
import subprocess
import sys
from pathlib import Path
import os

# --unmutated: analyse each buggy version's ORIGINAL (un-mutated) methods once,
# with the same failing test. Output key: "{entry_id}_unmutated_{model}".
UNMUTATED = "--unmutated" in sys.argv

# --full-method: feed the LLM the WHOLE method body (no CFG markers, no
# tree-climber) instead of the CFG-annotated coverage task. Ablation baseline.
# Logs and ground-truth keys are tagged "-fullbody" so they coexist with CFG runs.
FULL_METHOD = "--full-method" in sys.argv
#google/gemma-3-12b-it - 8001
#deepseek- “RedHatAI/DeepSeek-Coder-V2-Lite-Instruct-FP8”-8004
#qwen - Qwen/Qwen2.5-Coder-14B-Instruct- 8002
#mistral- mistralai/Ministral-3-14B-Instruct-2512 - 8003

os.environ["LLM_BASE_URL"] = "http://localhost:8001/v1"
os.environ["LLM_MODEL"]    = "google/gemma-3-12b-it"
os.environ["OPENAI_API_KEY"] = "not set"

'''
os.environ["LLM_BASE_URL"] = "https://api.openai.com/v1"
os.environ["LLM_MODEL"]    = "gpt-4o-mini"
os.environ["OPENAI_API_KEY"] = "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"
'''

py_file_path = "main.py"
json_path = "data/raw/Cli_test_def.json"
callgraph_path = "data/raw/Cli-all_methods.json"
ground_truth_src = Path("data/output/Cli_Method_Coverage.json")

# Derive a model-name slug for the output file and JSON keys.
# e.g. "gpt-4o-mini" -> "gpt-4o-mini", "google/gemma-3-12b-it" -> "google-gemma-3-12b-it"
# In whole-method mode, tag the slug "-fullbody" so its ground-truth copy and log
# files stay separate from the CFG-annotated runs of the same model.
model_name = os.environ["LLM_MODEL"].replace("/", "-")
if FULL_METHOD:
    model_name = f"{model_name}-fullbody"

# Copy the ground truth once before any runs so all 3 runs append into the same file.
ground_truth_copy = ground_truth_src.with_name(
    f"{ground_truth_src.stem}_{model_name}.json"
)
if not ground_truth_copy.exists():
    shutil.copy2(ground_truth_src, ground_truth_copy)
    print(f"✓ Ground truth copy created: {ground_truth_copy}")
else:
    print(f"✓ Resuming into existing ground truth copy: {ground_truth_copy}")

# Load test definitions once (they don't change across runs).
try:
    with open(json_path, "r") as f:
        data = json.load(f)
except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
    print(f"Error loading JSON: {e}")
    raise
max_run = 15
for i in range(1, max_run):
    print(f"\n{'='*60}")
    print(f"RUN {i}/{max_run}  —  model: {model_name}")
    print(f"{'='*60}")

    for entry in data:
        project_name = entry.get("project_name")
        bug_number = entry.get("bug_number")
        test_name = entry.get("failed_tests")[0]
        test_definition = ""
        for u in entry.get("test_definitions", []):
            test_definition = u.get("code", "")
            break  # use the first test definition only

        entry_id = f"{project_name}-{bug_number}b"
        mutant_ids = entry.get("mutant_ids", [])

        # Unmutated mode needs no mutants — it analyses the original methods.
        if not UNMUTATED and not mutant_ids:
            print(f"⚠ Skipping {entry_id}: no mutant_ids in JSON")
            continue

        if not test_definition.strip():
            print(f"⚠ Skipping {entry_id}: test definition is empty (status={entry.get('test_definitions', [{}])[0].get('status', 'unknown')})")
            continue

        # Skip projects already analysed in a previous session — a completed
        # log file means this (project, run, model) combination is done.
        if UNMUTATED:
            log_path = f"Lang_results/log_{entry_id}_unmut_run{i}_{model_name}.txt"
        else:
            log_path = f"Lang_results/log_{entry_id}_run{i}_{model_name}.txt"
        if Path(log_path).exists():
            print(f"⏭ Skipping {entry_id}: log already exists ({log_path})")
            continue

        # Pass all per-entry and per-run info to main.py as env vars.
        run_env = os.environ.copy()
        run_env["TEST_NAME"] = test_name
        run_env["TEST_DEFINITION"] = test_definition
        run_env["PROJECT_NAME"] = project_name
        run_env["BUG_NUMBER"] = bug_number
        run_env["GROUND_TRUTH_PATH"] = str(ground_truth_copy)
        
        run_env["UNMUTATED"] = "1"
        run_env["ENTRY_ID"] = entry_id
        run_env["RUN_NUMBER"] = str(i)
        run_env["MUTANT_IDS"] = "\n".join(mutant_ids)
        if FULL_METHOD:
            run_env["FULL_METHOD_BODY"] = "1"

        with open(log_path, "w") as log_file:
            subprocess.run(
                ["python3", py_file_path, callgraph_path],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=run_env,
                check=False,
            )

# finetune/

Supervised fine-tuning (LoRA) of **Gemma-3-12B-IT** for the CFG coverage-reconstruction
agent in this repo. The agent reads Java methods through `get_method_definition`
calls and predicts which lines a failing test executed. The training targets come
from the **dynamic coverage oracle**, not from a teacher model, so every gold
answer is correct by construction.

> This folder is not standalone. It imports the agent from the repo root
> (`graph_nodes.py`, `callgraph_tools.py`, `covTask.py`, `mutation_resolver.py`,
> `state.py`, `llm_client.py`). Run every command from the repo root.

## Results so far

| | |
|---|---|
| Base model | `google/gemma-3-12b-it` |
| Method | LoRA, rank 32, alpha 64, dropout 0.05, all linear layers |
| Data | 4,335 train / 637 val records (one record = one agent turn), from Math + Gson |
| Training | 1 epoch, 542 steps, lr 1e-4 cosine, effective batch 8, bf16, cutoff 16,384 tokens, about 3.4 h |
| Loss | train 0.120, eval 0.091 |

These are training losses only. Coverage F1 on the held-out projects has **not been
measured yet**; see [Evaluating](#4-evaluate-on-held-out-projects).

## Split policy (read before reporting any number)

| Project | Role |
|---|---|
| Lang, Chart, Cli, Csv | **Held out.** Never trained on. Fine-tuned numbers are reported only on these. |
| Math | Trained on. **No fine-tuned number may be reported on Math.** |
| Gson | Trained on. It isn't one of the paper's evaluated projects. |
| Any new project | Training data by default (`HELD_OUT_PROJECTS` in the scripts) |

- Train/validation is split **by bug version, never by mutant**, because mutants of
  one bug version share the same methods.
- Only mutants are training instances. Unmutated baseline runs are excluded,
  because they are the condition the paper's Table II reports on.
- `build_sft_dataset.py` refuses held-out projects unless you pass `--allow-held-out`.
  Don't pass it for a training build.

## Files

| File | What it does |
|---|---|
| `run_finetune.sh` | End-to-end driver: `build` → `train` → `merge` → `serve` |
| `build_sft_dataset.py` | Builds the LLaMA-Factory (alpaca-format) SFT dataset from the coverage oracle. **This produced the data the current model was trained on.** |
| `tier1_channels.py` | Optional extra target channels for `build_sft_dataset.py --channels tier1` (branch direction, hit buckets, NOT_EXECUTED methods). Not used in the current model. |
| `train_gemma3_lora.yaml` | LLaMA-Factory training config. The comments explain each memory and packing choice. |
| `validate_new_projects.py` | Read-only schema check for a new project's data files. Exits non-zero on failure. |
| `build_seed_tasks.py` | Teacher-distillation path, step 1: enumerates (mutant, failing test) tasks and assigns splits |
| `generate_teacher_traces.py` | Teacher-distillation path, step 2: runs a teacher LLM over the seed tasks and records full traces |
| `CLAUDE.md` | Longer design notes: split rationale, balancing, data format, known data issues |

There are two dataset pipelines here:

1. **Oracle-derived SFT** (`build_sft_dataset.py`) is what the current model uses.
2. **Teacher distillation** (`build_seed_tasks.py` → `generate_teacher_traces.py`)
   is CodeReasoner-style and only partly built. The filter and export steps
   (`filter_traces.py`, `export_sft_dataset.py`) don't exist yet.

## How the training data is built

`build_sft_dataset.py` calls the agent's own `build_prompt_node`. Because of that,
training prompts are byte-identical to inference prompts. Inference is single-turn
(history is folded into the user message every iteration), so
**one agent iteration = one training record**.

Each trajectory walks the call tree depth-first. Each turn either fetches one
method or emits `COVERAGE` / `RETURN` blocks for methods whose callees have all been
fetched. The final turn is `DONE`. Gold lines are limited to lines that carry a CFG
marker and that the oracle also records (markers ∩ oracle). Partially covered
methods are kept on purpose, because they teach the model not to mark every line.

Main options:

| Flag | Default in `run_finetune.sh` | Meaning |
|---|---|---|
| `--projects` | `Math,Gson` | Training projects |
| `--reason` | `none` | `none` = answer-only control; `template` = adds a derived rationale line |
| `--max-per-version` | 15 | Cap per bug version. Math-18 and Math-20 alone are about 45% of Math mutants. |
| `--max-per-method` | 40 | Cap per method |
| `--max-tokens` | 15000 | Drops over-length records so none get truncated. LLaMA-Factory would cut the *end* of the prompt, which holds the state the answer depends on. |
| `--channels` | `none` | `tier1` adds OUTCOMES and NOT_EXECUTED blocks |
| `--oracle-dir` | `/mnt/data/mutated_codes` | Directory holding `<Proj>_All_Bugs_Merged.json` (the source-of-truth oracle) |

The build writes `data/sft/{sft_train.json, sft_val.json, dataset_info.json, manifest.json}`.
`manifest.json` records the counts and the reason each dropped record was dropped.

## Setup

You need:

- **The repo root**, including its Python dependencies (`pip install -r requirements.txt`).
- **The data**, which isn't in git:
  - `data/raw/` and `data/output/`: per-project callgraph, test definitions,
    mutation info and coverage. Run `validate_new_projects.py` to check them.
  - the oracle directory (`--oracle-dir`).
- **The tree-climber CFG server** on `localhost:8010`. The build calls it once per
  method and aborts if it can't reach it.
- **LLaMA-Factory** (`pip install -e <path-to-LLaMA-Factory>`), plus `liger-kernel`.
- **A GPU** that can run Gemma-3-12B LoRA in bf16 with 16k-token sequences.
- **vLLM**, only if you want to serve the merged model.

### Paths you must edit

The scripts use paths from the original machine:

| File | Setting |
|---|---|
| `run_finetune.sh` | `REPO`, `LF` (LLaMA-Factory checkout), `VLLM_PY` (Python with vLLM installed) |
| `train_gemma3_lora.yaml` | `dataset_dir`, `output_dir`. Keep these absolute, because the script `cd`s into LLaMA-Factory before training. |
| `build_sft_dataset.py` | `DEFAULT_ORACLE_DIR`, or pass `--oracle-dir` |

## Running

```bash
# from the repo root
bash finetune/run_finetune.sh build    # 1. dataset  -> data/sft/
bash finetune/run_finetune.sh train    # 2. LoRA SFT -> saves/gemma3-12b-navbench-lora/
bash finetune/run_finetune.sh merge    # 3. merged   -> saves/gemma3-12b-navbench-merged/
bash finetune/run_finetune.sh serve    # 4. vLLM on :8001 as "navbench-gemma3-12b-sft"
```

`all` runs steps 1–3.

### 4. Evaluate on held-out projects

```bash
export LLM_BASE_URL=http://localhost:8001/v1
export LLM_MODEL=navbench-gemma3-12b-sft
python3 run_parallel.py --workers 4      # Lang / Chart / Cli / Csv only
python3 confusion_matrix.py              # report F1, not recall alone
```

The model is served under its own name on purpose. Output file names are built
from `LLM_MODEL`, so serving it as `google/gemma-3-12b-it` would overwrite the
baseline Gemma results.

**Use F1, not recall.** Recall alone doesn't penalize marking every line as
executed.

`main.py` caps inference at 15 iterations, but some training trajectories are
longer (about one turn per covered method). Raise `max_iterations` if long cases
fail to finish.

## Known caveats

- The current dataset was built on Aug 5. `build_sft_dataset.py` and
  `tier1_channels.py` were edited on Aug 12, so a rebuild with the same flags may
  not reproduce the same data exactly.
- `enable_liger_kernel: true` didn't prevent the fp32-logits out-of-memory error at
  24k tokens. The real fix is the 16,384-token cutoff, paired with
  `--max-tokens 15000`. See the comments in `train_gemma3_lora.yaml`.
- Sequence packing is off because flash-attn's varlen kernel isn't available with
  this CUDA build. Without it, packing would be slower.
- Lang resolves only about 50% of ground-truth method names against its callgraph
  (other projects resolve 79–95%). Look into this before drawing conclusions from
  Lang numbers.

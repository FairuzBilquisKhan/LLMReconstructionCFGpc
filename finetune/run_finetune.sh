#!/usr/bin/env bash
# run_finetune.sh — end-to-end: build dataset -> LoRA SFT -> merge -> serve.
#
# Prerequisites:
#   * tree-climber CFG server on :8010   (build step calls it once per method)
#   * a GPU with enough memory for Gemma-3-12B LoRA in bf16
#   * pip install -e /mnt/data/LLaMA-Factory
#
# Stage 1 is the ANSWER-ONLY CONTROL (--reason none). Run it, measure, and only
# then rebuild with --reason template to test whether derived rationales help.
#
# Usage:
#   bash finetune/run_finetune.sh build      # dataset only
#   bash finetune/run_finetune.sh train      # train only
#   bash finetune/run_finetune.sh merge      # export merged weights
#   bash finetune/run_finetune.sh serve      # vLLM on :8001 for run_main.py
#   bash finetune/run_finetune.sh all

set -euo pipefail

REPO=/mnt/data/LLMReconstructionCFG
LF=/mnt/data/LLaMA-Factory
OUT=$REPO/data/sft
# All outputs live under this repo, never under LLaMA-Factory. The YAML's
# output_dir is absolute for the same reason (train() does `cd "$LF"`, so a
# relative path would land in LLaMA-Factory's tree). Keep the two in sync.
ADAPTER=$REPO/saves/gemma3-12b-navbench-lora
MERGED=$REPO/saves/gemma3-12b-navbench-merged
MERGE_CFG=$REPO/saves/navbench_merge.yaml
# Must differ from any baseline LLM_MODEL, or fine-tuned results overwrite them.
SERVED_NAME=navbench-gemma3-12b-sft
STEP=${1:-all}

# THREE separate virtualenvs are involved; none of them is the shell's active one:
#   train/merge -> LLaMA-Factory's venv  (llamafactory-cli, torch 2.13+cu130)
#   serve       -> project_vllm's venv   (vllm 0.22, torch 2.11+cu130)
#   build       -> system python3        (needs only stdlib + this repo)
# vLLM is NOT installed in the LLaMA-Factory venv, and llamafactory-cli is not in
# project_vllm's. Each step invokes its own interpreter by absolute path so no
# `source .../activate` is needed and the active shell env is irrelevant.
LF_CLI="$LF/.venv/bin/llamafactory-cli"
VLLM_PY="/mnt/data/project_vllm/venv/bin/python"
if [[ ! -x "$LF_CLI" ]]; then
  LF_CLI="$(command -v llamafactory-cli || true)"
fi
if [[ -z "$LF_CLI" ]]; then
  echo "llamafactory-cli not found. Expected $LF/.venv/bin/llamafactory-cli" >&2
  exit 1
fi

build() {
  echo "== building SFT dataset (answer-only control) =="
  # Projects: Math + Gson. Lang/Chart/Cli/Csv are held out and the builder
  # refuses to include them without --allow-held-out.
  # NOTE: no fine-tuned number may be reported on Math.
  python3 "$REPO/finetune/build_sft_dataset.py" \
    --projects Math,Gson \
    --components turn,d4 \
    --reason none \
    --max-per-version 15 \
    --max-per-method 40 \
    --max-tokens 15000 \
    --out data/sft
  echo
  python3 -c "import json;m=json.load(open('$OUT/manifest.json'));print(json.dumps(m['counts'],indent=2));print('dropped:',m['dropped'])"
}

train() {
  echo "== LoRA SFT =="
  # expandable_segments reduces fragmentation. Trajectory prompts vary a lot in
  # length (p50 ~7k tokens, max ~27k), so allocation sizes swing widely and the
  # caching allocator fragments without it.
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  cd "$LF"
  "$LF_CLI" train "$REPO/finetune/train_gemma3_lora.yaml"
}

merge() {
  echo "== merging LoRA into base weights =="
  mkdir -p "$REPO/saves"
  cat > "$MERGE_CFG" <<EOF
model_name_or_path: google/gemma-3-12b-it
adapter_name_or_path: $ADAPTER
template: gemma3
finetuning_type: lora
export_dir: $MERGED
export_size: 5
export_legacy_format: false
EOF
  cd "$LF"
  "$LF_CLI" export "$MERGE_CFG"
}

serve() {
  # DISTINCT served-model-name on purpose. run_main.py:40 builds every output
  # path from LLM_MODEL:
  #     model_name = os.environ["LLM_MODEL"].replace("/", "-")
  #     <Proj>_Method_Coverage_<model_name>.json,
  #     <Proj>_results/experiment_log_<entry>_run<i>_<model_name>.txt
  # Serving this as "google/gemma-3-12b-it" would make fine-tuned runs overwrite
  # the baseline gemma-3 results that the paper reports.
  echo "== serving MERGED fine-tuned model on :8001 as '$SERVED_NAME' =="
  echo "   set these before running run_main.py / run_parallel.py:"
  echo "     LLM_BASE_URL=http://localhost:8001/v1"
  echo "     LLM_MODEL=$SERVED_NAME"
  if [[ ! -x "$VLLM_PY" ]]; then
    echo "vLLM python not found at $VLLM_PY" >&2; exit 1
  fi
  "$VLLM_PY" -m vllm.entrypoints.openai.api_server \
    --model "$MERGED" \
    --served-model-name "$SERVED_NAME" \
    --port 8001 \
    --max-model-len 24576
}

case "$STEP" in
  build) build ;;
  train) train ;;
  merge) merge ;;
  serve) serve ;;
  all)   build; train; merge
         echo
         echo "Now start the CFG server (:8010) and:"
         echo "  bash finetune/run_finetune.sh serve"
         echo "Then evaluate on a HELD-OUT project:"
         echo "  python3 run_parallel.py --workers 4     # Lang/Chart/Cli/Csv only"
         echo "  python3 confusion_matrix.py             # F1, not recall alone"
         ;;
  *) echo "unknown step: $STEP"; exit 1 ;;
esac

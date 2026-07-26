#!/bin/bash
# GSM8K 5-shot, generation length 512 -- the single benchmark cell used for
# head-to-head comparisons against other fast-decoding methods.
#
# Reported metrics per run (printed in the final table and stored in the results JSON
# under "llada_inference_stats"):
#   - accuracy   : exact_match / math_verify from lm_eval
#   - throughput : Avg TPS  = total generated tokens / total generation wall time
#   - tokens/step: Avg TPF  = total generated tokens / total NFE (model forward passes)
#
# Usage:
#   bash scripts/eval_llada_gsm8k_512.sh [model] [algs] [draft_steps]
#   bash scripts/eval_llada_gsm8k_512.sh GSAI-ML/LLaDA-1.5 "static freedave" 4
#
# Env overrides: LENGTH, BLOCK_LENGTH, NSHOT, TAU, EARLY_EXIT, DUAL_CACHE,
#                DRAFT_MODE, EAGER_ACCEPTANCE_MODE, CHAT_TEMPLATE, LIMIT, OUT_ROOT
set -euo pipefail

model="${1:-"GSAI-ML/LLaDA-1.5"}"
algs="${2:-"static parallel freedave freedave++"}"
draft_steps="${3:-4}"

model_basename=$(basename "$model")
EVAL_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TASK_INCLUDE_PATH="${EVAL_ROOT}/tasks"
export HF_ALLOW_CODE_EVAL=1

# Task / decoding configs (the paper's GSM8K-512 cell)
TASK="gsm8k_math_verify"
NSHOT="${NSHOT:-5}"
LENGTH="${LENGTH:-512}"
BLOCK_LENGTH="${BLOCK_LENGTH:-32}"
STEPS="${LENGTH}"          # steps == length  =>  one token per step for the baseline
TEMPERATURE="${TEMPERATURE:-0}"
ALG_TEMP="${ALG_TEMP:-0}"  # unmasking temperature; -1: l2r, 0: static
TAU="${TAU:-0.95}"         # confidence threshold for parallel / freedave++

EARLY_EXIT="${EARLY_EXIT:-True}"
DUAL_CACHE="${DUAL_CACHE:-True}"
DRAFT_MODE="${DRAFT_MODE:-tree_attention}"
EAGER_ACCEPTANCE_MODE="${EAGER_ACCEPTANCE_MODE:-False}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-True}"
OUT_ROOT="${OUT_ROOT:-evals_results}"

extra_args=()
if [ "${CHAT_TEMPLATE}" == "True" ]; then
    extra_args+=(--apply_chat_template)
fi
if [ -n "${LIMIT:-}" ]; then   # e.g. LIMIT=20 for a quick smoke test
    extra_args+=(--limit "${LIMIT}")
fi

echo "Model: ${model} | Task: ${TASK} (${NSHOT}-shot) | Length: ${LENGTH} | Block: ${BLOCK_LENGTH}"
echo "Algorithms: ${algs}"

run_eval () {
    local tag="$1"; shift
    local decoding_args="$1"; shift
    local output_path="${OUT_ROOT}/${model_basename}/${TASK}-ns${NSHOT}-len${LENGTH}-${tag}"

    echo "=============================================================="
    echo "Decoding Strategy: ${tag}"
    echo "Output: ${output_path}"
    echo "=============================================================="

    # Single GPU: multi-GPU data parallel splits the timing stats across ranks,
    # so throughput / tokens-per-step are only meaningful with one process.
    LLADA_INFERENCE_STATS_JSON="${output_path}/inference_stats.json" \
    accelerate launch --num_processes 1 eval_llada.py --model llada \
        --model_args "pretrained=${model},max_new_tokens=${LENGTH},diffusion_steps=${STEPS},block_length=${BLOCK_LENGTH},temperature=${TEMPERATURE},alg_temp=${ALG_TEMP},dual_cache=${DUAL_CACHE},early_exit=${EARLY_EXIT}${decoding_args}" \
        --include_path "${TASK_INCLUDE_PATH}" \
        --tasks "${TASK}" \
        --num_fewshot "${NSHOT}" \
        --batch_size 1 \
        --output_path "${output_path}" \
        --log_samples \
        --confirm_run_unsafe_code \
        "${extra_args[@]}"
}

for alg in ${algs}; do
    case "${alg}" in
        static)      # one-token-per-step baseline (greedy, with cache)
            run_eval "base" ""
            ;;
        parallel)    # confidence-aware parallel decoding (Fast-dLLM style)
            run_eval "parallel-tau=${TAU}" ",confidence_threshold=${TAU}"
            ;;
        freedave)    # FreeDave: lossless draft-and-verify on top of the static baseline
            run_eval "freedave-d=${draft_steps}" \
                ",decoding_alg=freedave,draft_steps=${draft_steps},draft_mode=${DRAFT_MODE},eager_acceptance_mode=${EAGER_ACCEPTANCE_MODE}"
            ;;
        freedave++)  # confidence-aware FreeDave
            run_eval "freedave-d=${draft_steps}-tau=${TAU}" \
                ",decoding_alg=freedave,draft_steps=${draft_steps},confidence_threshold=${TAU},draft_mode=${DRAFT_MODE},eager_acceptance_mode=${EAGER_ACCEPTANCE_MODE}"
            ;;
        *)
            echo "Algorithm not supported: ${alg}"
            ;;
    esac
done

echo
echo "Summarize with: python scripts/summarize_results.py ${OUT_ROOT}/${model_basename}"

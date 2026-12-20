#!/usr/bin/env bash
# Example evaluation script for Qwen3-VL base models (Instruct / Thinking).
# Usage:
#   GPU=0 bash Inference/qwen3_vl/run_eval.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GPU="${GPU:-0}"
MODEL_NAME="${MODEL_NAME:-Qwen3-VL-4B-Instruct}"   # Qwen3-VL-4B-Instruct or Qwen3-VL-8B-Instruct
MODEL_PATH="${MODEL_PATH:-${ROOT}/final_model/BaseModel/${MODEL_NAME}}"
OUT_DIR="${OUT_DIR:-${ROOT}/outputs/${MODEL_NAME}}"
mkdir -p "${OUT_DIR}"

for SCENE in \
  "TEST_PCB/Test_PCB.json:Test_PCB_results.json" \
  "TEST_Textures/Test_Textures.json:Test_Textures_results.json" \
  "Test_Workpieces/Test_Workpieces.json:Test_Workpieces_results.json"
do
  JSON_REL="${SCENE%%:*}"
  OUT_NAME="${SCENE##*:}"
  CUDA_VISIBLE_DEVICES="${GPU}" python "${ROOT}/Inference/qwen3_vl/eval_instruct.py" \
    --json_file "${ROOT}/M3-AD-Bench/${JSON_REL}" \
    --base_dir "${ROOT}/M3-AD-Bench" \
    --output_json_path "${OUT_DIR}/${OUT_NAME}" \
    --model_path "${MODEL_PATH}" \
    --gpu_mem_util 0.85 \
    --temperature 0.2
done

# For Qwen3-VL Thinking models, replace eval_instruct.py with eval_thinking.py.

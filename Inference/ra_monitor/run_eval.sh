#!/usr/bin/env bash
# Example evaluation script for RA-Monitor (4B / 8B) on M3-AD-Bench.
# Usage:
#   GPU=0 bash Inference/ra_monitor/run_eval.sh
#   MODEL_NAME=RA-Monitor-8B TEMP=0.1 GPU=0 bash Inference/ra_monitor/run_eval.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GPU="${GPU:-0}"
MODEL_NAME="${MODEL_NAME:-RA-Monitor-4B}"          # RA-Monitor-4B or RA-Monitor-8B
MODEL_PATH="${MODEL_PATH:-${ROOT}/final_model/RA-Monitor/${MODEL_NAME}}"
TEMP="${TEMP:-0.2}"                                # 0.2 for 4B, 0.1 for 8B
OUT_DIR="${OUT_DIR:-${ROOT}/outputs/${MODEL_NAME}}"
mkdir -p "${OUT_DIR}"

for SCENE in \
  "TEST_PCB/Test_PCB.json:Test_PCB_results.json" \
  "TEST_Textures/Test_Textures.json:Test_Textures_results.json" \
  "Test_Workpieces/Test_Workpieces.json:Test_Workpieces_results.json"
do
  JSON_REL="${SCENE%%:*}"
  OUT_NAME="${SCENE##*:}"
  CUDA_VISIBLE_DEVICES="${GPU}" python "${ROOT}/Inference/ra_monitor/eval_ra_monitor.py" \
    --json_file "${ROOT}/M3-AD-Bench/${JSON_REL}" \
    --base_dir "${ROOT}/M3-AD-Bench" \
    --output_json_path "${OUT_DIR}/${OUT_NAME}" \
    --model_path "${MODEL_PATH}" \
    --gpu_mem_util 0.85 \
    --temperature "${TEMP}"
done

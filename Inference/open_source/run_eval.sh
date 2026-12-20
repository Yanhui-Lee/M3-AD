#!/usr/bin/env bash
# Example evaluation script for open-source VLM baselines in Table 1 / Table 4:
#   InternVL-3.5 (4B/8B), LLaVA-OneVision-SI (7B),
#   Qwen2-VL-Instruct (2B/7B), Qwen2.5-VL-Instruct (3B/7B/72B),
#   Anomaly-R1 (3B), IAD-R1 (3B/7B)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GPU="${GPU:-0}"
OUT_DIR="${OUT_DIR:-${ROOT}/outputs/open_source}"
mkdir -p "${OUT_DIR}"

# Replace TEST_PCB/Test_PCB.json with TEST_Textures/Test_Textures.json or
# Test_Workpieces/Test_Workpieces.json to evaluate the other two scenes.

# --- 1. InternVL-3.5 (4B / 8B) ---
# CUDA_VISIBLE_DEVICES="${GPU}" python "${ROOT}/Inference/open_source/eval_internvl.py" \
#   --json_file "${ROOT}/M3-AD-Bench/TEST_PCB/Test_PCB.json" \
#   --base_dir "${ROOT}/M3-AD-Bench" \
#   --output_json_path "${OUT_DIR}/InternVL3_5-8B_Test_PCB_results.json" \
#   --model_path /path/to/InternVL3_5-8B

# --- 2. LLaVA-OneVision-SI (7B) ---
# CUDA_VISIBLE_DEVICES="${GPU}" python "${ROOT}/Inference/open_source/eval_llava.py" \
#   --json_file "${ROOT}/M3-AD-Bench/TEST_PCB/Test_PCB.json" \
#   --base_dir "${ROOT}/M3-AD-Bench" \
#   --output_json_path "${OUT_DIR}/LLaVA-OneVision-SI-7B_Test_PCB_results.json" \
#   --model_path /path/to/llava-onevision-qwen2-7b-si \
#   --max_model_len 8192 --max_tokens 8192

# --- 3. Qwen2-VL-Instruct (2B / 7B) & Qwen2.5-VL-Instruct (3B / 7B / 72B) ---
# CUDA_VISIBLE_DEVICES="${GPU}" python "${ROOT}/Inference/open_source/eval_vllm_generic.py" \
#   --json_file "${ROOT}/M3-AD-Bench/TEST_PCB/Test_PCB.json" \
#   --base_dir "${ROOT}/M3-AD-Bench" \
#   --output_json_path "${OUT_DIR}/Qwen2.5-VL-7B_Test_PCB_results.json" \
#   --model_path /path/to/Qwen2.5-VL-7B-Instruct \
#   --gpu_mem_util 0.85

# --- 4. Anomaly-R1 (3B) & IAD-R1 (3B / 7B) (Qwen2.5-VL based) ---
# CUDA_VISIBLE_DEVICES="${GPU}" python "${ROOT}/Inference/open_source/eval_vllm_generic.py" \
#   --json_file "${ROOT}/M3-AD-Bench/TEST_PCB/Test_PCB.json" \
#   --base_dir "${ROOT}/M3-AD-Bench" \
#   --output_json_path "${OUT_DIR}/IAD-R1-7B_Test_PCB_results.json" \
#   --model_path /path/to/IAD-R1-7B \
#   --gpu_mem_util 0.85

echo "Uncomment the desired baseline block in $0 and set --model_path to run."

#!/usr/bin/env bash
# Example evaluation script for commercial VLM baselines in Table 1 / Table 4:
#   GPT-5.1-nano, GPT-5.1-mini, Gemini-2.5-Flash-Lite, Claude-Sonnet-4.6
# Requires: export OPENAI_API_KEY="your-api-key"
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT}/outputs/commercial}"
mkdir -p "${OUT_DIR}"

: "${OPENAI_API_KEY:?Please set OPENAI_API_KEY before running commercial evaluation.}"

# Replace TEST_PCB/Test_PCB.json with TEST_Textures/Test_Textures.json or
# Test_Workpieces/Test_Workpieces.json to evaluate the other two scenes.

# --- 1. GPT-5.1-nano ---
python "${ROOT}/Inference/commercial/eval_gpt.py" \
  --json_file "${ROOT}/M3-AD-Bench/TEST_PCB/Test_PCB.json" \
  --base_dir "${ROOT}/M3-AD-Bench" \
  --output_json_path "${OUT_DIR}/gpt-5.1-nano_Test_PCB_results.json" \
  --openai_model gpt-5.1-nano

# --- 2. GPT-5.1-mini (uncomment to run) ---
# python "${ROOT}/Inference/commercial/eval_gpt_mini.py" \
#   --json_file "${ROOT}/M3-AD-Bench/TEST_PCB/Test_PCB.json" \
#   --base_dir "${ROOT}/M3-AD-Bench" \
#   --output_json_path "${OUT_DIR}/gpt-5.1-mini_Test_PCB_results.json" \
#   --openai_model gpt-5.1-mini

# --- 3. Gemini-2.5-Flash-Lite (uncomment to run) ---
# python "${ROOT}/Inference/commercial/eval_gemini.py" \
#   --json_file "${ROOT}/M3-AD-Bench/TEST_PCB/Test_PCB.json" \
#   --base_dir "${ROOT}/M3-AD-Bench" \
#   --output_json_path "${OUT_DIR}/gemini-2.5-flash-lite_Test_PCB_results.json" \
#   --openai_model gemini-2.5-flash-lite

# --- 4. Claude-Sonnet-4.6 (uncomment to run) ---
# python "${ROOT}/Inference/commercial/eval_claude.py" \
#   --json_file "${ROOT}/M3-AD-Bench/TEST_PCB/Test_PCB.json" \
#   --base_dir "${ROOT}/M3-AD-Bench" \
#   --output_json_path "${OUT_DIR}/claude-sonnet-4.6_Test_PCB_results.json" \
#   --openai_model claude-sonnet-4-6

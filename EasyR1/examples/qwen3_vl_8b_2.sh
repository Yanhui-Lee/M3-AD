#!/bin/bash
set -euo pipefail
set -x

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/final_model/SFT/RAWS-Qwen3-VL-8B-Reflection}"

python3 -m verl.trainer.main     config="${PROJECT_ROOT}/EasyR1/examples/config_m3-ad.yaml"     data.train_files="${PROJECT_ROOT}/easy_r1_rl_format_data.json"     data.val_files="${PROJECT_ROOT}/val_empty.json"     data.image_dir="${PROJECT_ROOT}/M3-AD-FT"     data.format_prompt="${PROJECT_ROOT}/EasyR1/examples/format_prompt/IAD.jinja"     worker.reward.reward_function="${PROJECT_ROOT}/EasyR1/examples/reward_function/IAD.py:compute_score"     worker.actor.model.model_path="${MODEL_PATH}"     trainer.experiment_name=ra_monitor_8b     trainer.n_gpus_per_node=4     trainer.total_epochs=2

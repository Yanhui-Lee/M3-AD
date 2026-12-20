<div align="center">

# 🔥 M3-AD & RA-Monitor

### **M3-AD: Reflection-aware Multi-modal, Multi-category, and Multi-dimensional Benchmark and Framework for Industrial Anomaly Detection**

*🎯 NeurIPS 2026 Submission*

Chao Huang<sup>1</sup>, Yanhui Li<sup>1</sup>, Hongxi Huang<sup>1</sup>, Yunkang Cao<sup>2</sup>, Wei Wang<sup>1</sup>, Jie Wen<sup>3</sup>, Zhihua Wang<sup>1,4*</sup>, Wenqi Ren<sup>1</sup>, Xiaochun Cao<sup>1</sup>

<sup>1</sup>School of Cyber Science and Technology, Sun Yat-sen University, Shenzhen Campus &nbsp;|&nbsp;
<sup>2</sup>School of Artificial Intelligence and Robotics, Hunan University &nbsp;|&nbsp;
<sup>3</sup>School of Computer Science and Technology, Harbin Institute of Technology, Shenzhen &nbsp;|&nbsp;
<sup>4</sup>SunYield Technology Co., LTD

[![HuggingFace Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-RA--Monitor-yellow.svg)](https://huggingface.co/yanhui01/RA-Monitor)
[![HuggingFace Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-M3--AD--Dataset-blue.svg)](https://huggingface.co/datasets/yanhui01/M3-AD-Dataset)

</div>

---

## 🌟 Overview

- 📦 **M3-AD Dataset**: Consists of the reflection-aligned training dataset **M3-AD-FT** and the cross-category evaluation benchmark **M3-AD-Bench**, unified under a three-level anomaly taxonomy.
- 🧠 **RA-Monitor**: A two-stage reflection-aware framework (**Stage 1: RAWS** + **Stage 2: RCRL**) that triggers `<reflection>` for self-correction when initial predictions are unreliable while preserving efficient direct inference on easy samples.
- 🏆 **SOTA Performance**: RA-Monitor-4B / 8B outperform leading open-source and commercial MLLMs across anomaly detection (Acc / Bal-Acc), fine-grained type recognition (Type F1), and spatial localization (Loc F1) on M3-AD-Bench.

<p align="center">
  <img src="Image/teaser.jpg" width="95%" alt="M3-AD Teaser" />
</p>

---

## 📁 Project Structure

```text
M3-AD/
├── M3-AD-FT/                    # Training images and masks
├── M3-AD-Bench/                 # Test images, masks, and evaluation JSONs
├── data/                        # Stage 1 SFT JSONs and dataset_info.json
├── easy_r1_rl_format_data.json  # Stage 2 RCRL training data
├── Caption_Generation/          # Thinking / Reflection trajectory generation scripts
├── train/                       # Stage 1 SFT code & Stage 2 reward implementations
├── scripts/train/PA_SFT/        # Stage 1 (RAWS) launch scripts
├── EasyR1/                      # Stage 2 (RCRL) GRPO framework and training configs
├── Inference/                   # Evaluation scripts for RA-Monitor and all open-source/commercial baselines
├── tools/                       # Unified evaluation metrics and output parsers
└── final_model/                 # Base models (BaseModel/) and RA-Monitor checkpoints
```

---

## ⚙️ 1. Environment Setup

Built on Python 3.10 + CUDA 12.x. We recommend separate Conda environments for training ([`requirements_train.txt`](requirements_train.txt)) and inference ([`requirements_infer.txt`](requirements_infer.txt)):

```bash
cd M3-AD

# Training environment (PyTorch 2.8.0 / Transformers 4.57.0 / DeepSpeed / vLLM 0.11.0 / EasyR1)
conda create -n M3ADTrain python=3.10 -y && conda activate M3ADTrain
pip install -r requirements_train.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
pip install -e EasyR1 --no-deps

# Inference & evaluation environment (PyTorch 2.9.0 / Transformers 4.57.3 / vLLM 0.13.0)
conda create -n M3AD python=3.10 -y && conda activate M3AD
pip install -r requirements_infer.txt
```

---

## 📦 2. Dataset (M3-AD-FT & M3-AD-Bench)

<p align="center">
  <img src="Image/Dataset.jpg" width="95%" alt="M3-AD-FT Pipeline" />
</p>

- 🤗 **Download**: [yanhui01/M3-AD-Dataset](https://huggingface.co/datasets/yanhui01/M3-AD-Dataset)
  ```bash
  huggingface-cli download --repo-type dataset yanhui01/M3-AD-Dataset --local-dir ./
  ```
- **M3-AD-FT** (image root: `M3-AD-FT/`):
  - Stage 1 SFT: `data/M3-AD/M3AD-SFT-REFLECTION.json` (`reflection`), `data/M3-AD/M3AD-SFT-THINK.json` (`think`)
  - Stage 2 RCRL: `easy_r1_rl_format_data.json`
- **M3-AD-Bench** (image root: `M3-AD-Bench/`):
  - Texture: `M3-AD-Bench/TEST_Textures/Test_Textures.json`
  - Workpiece: `M3-AD-Bench/Test_Workpieces/Test_Workpieces.json`
  - Electronic: `M3-AD-Bench/TEST_PCB/Test_PCB.json`
- **Thinking / Reflection Trajectory Generation** ([`Caption_Generation/`](Caption_Generation/)):
  ```bash
  export ANTHROPIC_API_KEY="your-api-key"

  # Generate Thinking trajectories
  python Caption_Generation/generate_thinking.py \
    --input_json /path/to/input.json \
    --output_json /path/to/output_thinking.json \
    --image_root "$PWD/M3-AD-FT"

  # Generate Reflection trajectories
  python Caption_Generation/generate_reflection.py \
    --input_json /path/to/output_thinking.json \
    --output_json /path/to/output_reflection.json \
    --image_root "$PWD/M3-AD-FT"
  ```

---

## 🧠 3. Two-Stage Training (RA-Monitor)

<p align="center">
  <img src="Image/method.jpg" width="95%" alt="RA-Monitor Framework" />
</p>

### 🔥 Stage 1: RAWS

```bash
conda activate M3ADTrain
bash scripts/train/PA_SFT/raws_qwen3_vl_4b_reflection.sh   # 4B
bash scripts/train/PA_SFT/raws_qwen3_vl_8b_reflection.sh   # 8B
```

### ⚡ Stage 2: RCRL

- Config: [`EasyR1/examples/config_m3-ad.yaml`](EasyR1/examples/config_m3-ad.yaml)
- Reward: [`EasyR1/examples/reward_function/IAD.py`](EasyR1/examples/reward_function/IAD.py) ($R = 0.5 R_{\text{cons}} + 1.0 R_{\text{acc}} + 0.5 R_{\text{refl}}$, implemented in [`train/stage_rl/reward_process/`](train/stage_rl/reward_process/))

```bash
cd EasyR1
bash examples/qwen3_vl_4b.sh     # Loads final_model/SFT/RAWS-Qwen3-VL-4B-Reflection by default
bash examples/qwen3_vl_8b_2.sh   # Loads final_model/SFT/RAWS-Qwen3-VL-8B-Reflection by default
```

> Override the Stage 2 starting checkpoint via `MODEL_PATH=/path/to/checkpoint`.

---

## 🚀 4. Inference & Evaluation

- 🤗 **Model Weights**: [yanhui01/RA-Monitor](https://huggingface.co/yanhui01/RA-Monitor) (4B / 8B)
  ```bash
  huggingface-cli download yanhui01/RA-Monitor --local-dir ./final_model/RA-Monitor
  ```

### 4.1 Evaluating RA-Monitor

```bash
conda activate M3AD

# Evaluate all three scenes (4B; for 8B pass MODEL_NAME=RA-Monitor-8B TEMP=0.1)
GPU=0 bash Inference/ra_monitor/run_eval.sh

# Single-scene evaluation example
CUDA_VISIBLE_DEVICES=0 python Inference/ra_monitor/eval_ra_monitor.py \
  --json_file "$PWD/M3-AD-Bench/TEST_PCB/Test_PCB.json" \
  --base_dir "$PWD/M3-AD-Bench" \
  --model_path "$PWD/final_model/RA-Monitor/RA-Monitor-4B" \
  --output_json_path "$PWD/outputs/RA-Monitor-4B/Test_PCB_results.json" \
  --gpu_mem_util 0.8 --temperature 0.2
```

### 4.2 Evaluating Open-Source & Commercial Baselines

- **Qwen3-VL (Instruct / Thinking)**
  ```bash
  GPU=0 bash Inference/qwen3_vl/run_eval.sh

  # Single-scene evaluation for Qwen3-VL Thinking:
  CUDA_VISIBLE_DEVICES=0 python Inference/qwen3_vl/eval_thinking.py \
    --json_file "$PWD/M3-AD-Bench/TEST_PCB/Test_PCB.json" \
    --base_dir "$PWD/M3-AD-Bench" \
    --model_path /path/to/Qwen3-VL-8B-Thinking \
    --output_json_path "$PWD/outputs/qwen3vl_thinking_pcb.json"
  ```

- **Open-Source VLMs (InternVL / LLaVA / Qwen2-VL / Qwen2.5-VL / Anomaly-R1 / IAD-R1)**
  ```bash
  # See Inference/open_source/run_eval.sh, or run each script directly:
  CUDA_VISIBLE_DEVICES=0 python Inference/open_source/eval_internvl.py --json_file "$PWD/M3-AD-Bench/TEST_PCB/Test_PCB.json" --base_dir "$PWD/M3-AD-Bench" --model_path /path/to/InternVL3_5-8B --output_json_path "$PWD/outputs/internvl_pcb.json"
  CUDA_VISIBLE_DEVICES=0 python Inference/open_source/eval_llava.py --json_file "$PWD/M3-AD-Bench/TEST_PCB/Test_PCB.json" --base_dir "$PWD/M3-AD-Bench" --model_path /path/to/llava-onevision-7b-si --output_json_path "$PWD/outputs/llava_pcb.json"
  CUDA_VISIBLE_DEVICES=0 python Inference/open_source/eval_vllm_generic.py --json_file "$PWD/M3-AD-Bench/TEST_PCB/Test_PCB.json" --base_dir "$PWD/M3-AD-Bench" --model_path /path/to/Qwen2.5-VL-7B-Instruct --output_json_path "$PWD/outputs/qwen25vl_pcb.json"
  ```

- **Commercial MLLMs (GPT-5.1 / Gemini-2.5 / Claude-Sonnet-4.6)**
  ```bash
  export OPENAI_API_KEY="your-api-key"
  # Optional: export OPENAI_BASE_URL="https://your-compatible-endpoint/v1"

  # Example launcher (runs GPT-5.1-nano by default; edit script for other models):
  bash Inference/commercial/run_eval.sh

  # Direct single-model invocation:
  python Inference/commercial/eval_gpt.py --json_file "$PWD/M3-AD-Bench/TEST_PCB/Test_PCB.json" --base_dir "$PWD/M3-AD-Bench" --openai_model gpt-5.1-nano --output_json_path "$PWD/outputs/gpt_nano_pcb.json"
  python Inference/commercial/eval_gpt_mini.py --json_file "$PWD/M3-AD-Bench/TEST_PCB/Test_PCB.json" --base_dir "$PWD/M3-AD-Bench" --openai_model gpt-5.1-mini --output_json_path "$PWD/outputs/gpt_mini_pcb.json"
  python Inference/commercial/eval_gemini.py --json_file "$PWD/M3-AD-Bench/TEST_PCB/Test_PCB.json" --base_dir "$PWD/M3-AD-Bench" --openai_model gemini-2.5-flash-lite --output_json_path "$PWD/outputs/gemini_pcb.json"
  python Inference/commercial/eval_claude.py --json_file "$PWD/M3-AD-Bench/TEST_PCB/Test_PCB.json" --base_dir "$PWD/M3-AD-Bench" --openai_model claude-sonnet-4-6 --output_json_path "$PWD/outputs/claude_pcb.json"
  ```

---

## 📊 5. Experimental Results & Case Study

### Anomaly Detection & Fine-Grained Analysis

<p align="center">
  <img src="Image/accuracy.jpg" width="95%" alt="Anomaly Detection Results" />
</p>

<p align="center">
  <img src="Image/type%20%26%20location.jpg" width="95%" alt="Anomaly Type and Localization Results" />
</p>

### 🔍 Reflection Self-Correction Case Study

<p align="center">
  <img src="Image/casestudy.jpg" width="95%" alt="Figure 8 Case Study" />
</p>

---

## 🙏 6. Acknowledgements

This project is built upon the following awesome open-source repositories:
- [EasyR1](https://github.com/hiyouga/EasyR1) & [veRL](https://github.com/volcengine/verl): Multimodal RL training framework for Stage 2 (RCRL).
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) & [TRL](https://github.com/huggingface/trl): Supervised fine-tuning framework for Stage 1 (RAWS).
- [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) & [vLLM](https://github.com/vllm-project/vllm): Backbone vision-language models and high-throughput inference engine.

---

## 📝 7. Citation

```bibtex
@inproceedings{huang2026m3ad,
  title     = {{M3-AD}: Reflection-aware Multi-modal, Multi-category, and Multi-dimensional Benchmark and Framework for Industrial Anomaly Detection},
  author    = {Huang, Chao and Li, Yanhui and Huang, Hongxi and Cao, Yunkang and Wang, Wei and Wen, Jie and Wang, Zhihua and Ren, Wenqi and Cao, Xiaochun},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

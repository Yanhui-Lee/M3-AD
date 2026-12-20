#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
from unittest.mock import MagicMock

# ==================== 核心修复：必须放在最前面 ====================
# 在加载任何 vllm 相关组件之前，先占坑屏蔽掉报错的 deepseek 模块
mock_ds = MagicMock()
sys.modules["vllm.transformers_utils.configs.deepseek_vl2"] = mock_ds

from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from qwen_vl_utils import process_vision_info

import argparse
import json
from pathlib import Path
from tqdm import tqdm
import time
import os
from typing import Tuple

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])


# -------------------- IO utils --------------------

def safe_load_json_list(path: Path):
    """
    尝试读取一个 JSON list 文件；若不存在返回 []；
    若存在但损坏/解析失败，则备份并返回 []。
    """
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            return obj
        backup = path.with_suffix(path.suffix + f".backup_{int(time.time())}")
        path.rename(backup)
        print(f"[Warn] Output json is not a list. Backed up to: {backup}")
        return []
    except Exception as e:
        backup = path.with_suffix(path.suffix + f".corrupted_{int(time.time())}")
        try:
            path.rename(backup)
            print(f"[Warn] Output json corrupted. Backed up to: {backup}")
        except Exception:
            print(f"[Warn] Output json corrupted but failed to backup: {path}")
        print(f"[Warn] Corruption reason: {repr(e)}")
        return []


def atomic_write_json(path: Path, data):
    """
    原子写入：先写临时文件，再 replace 覆盖，避免中断导致 output.json 半截损坏。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def build_done_key(entry: dict):
    """
    为断点续跑构造 key：优先用 rel_image（输入json里的相对路径），否则用 image（绝对路径）。
    """
    if isinstance(entry, dict):
        if entry.get("rel_image"):
            return ("rel", str(entry["rel_image"]))
        if entry.get("image"):
            return ("abs", str(entry["image"]))
    return None

def extract_object_category(image_rel: str) -> Tuple[str, str]:
    """
    根据 image 相对路径提取大类和物体类别。
    例如:
      "PCB & Electronics/short_button/test/crack/xxx.png"
    返回:
      big_class = "PCB & Electronics"
      obj_class = "short_button"
    """
    prefix = str(Path(PROJECT_ROOT) / "M3-AD-FT") + "/"
    image_rel = image_rel[len(prefix):] if image_rel.startswith(prefix) else image_rel # 先转化成相对路径

    if not image_rel:
        return "", ""

    # 用操作系统分隔符切分，避免空格被误切
    parts = os.path.normpath(image_rel).split(os.sep)
    big_class = parts[0] if len(parts) >= 1 else ""
    obj_class = parts[1] if len(parts) >= 2 else ""
    return big_class, obj_class


# -------------------- main --------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--json_file",
        type=str,
        default=f"{PROJECT_ROOT}/M3-AD-Bench/Test_Workpieces/Test_Workpieces.json",
        help="测试图像的json文件（list，每个元素包含 image/question/answer）",
    )
    parser.add_argument(
        "--output_json_path",
        type=str,
        default=f"{PROJECT_ROOT}/outputs/Test_Workpieces_results.json",
        help="输出JSON文件路径（将实时写入，支持断点续跑）",
    )
    parser.add_argument(
        "--base_dir",
        type=str,
        default=f"{PROJECT_ROOT}/M3-AD-Bench",
        help="数据集根目录，用于拼接 item['image'] 相对路径",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=f"{PROJECT_ROOT}/final_model/BaseModel/Qwen3-VL-8B-Thinking",
        help="Qwen VL 模型路径",
    )
    parser.add_argument("--tp", type=int, default=1, help="tensor_parallel_size")
    parser.add_argument("--max_model_len", type=int, default=8192, help="max_model_len")
    parser.add_argument("--gpu_mem_util", type=float, default=0.7, help="gpu_memory_utilization")
    parser.add_argument("--max_tokens", type=int, default=8192, help="max new tokens")
    parser.add_argument("--temperature", type=float, default=0.0, help="temperature")

    # 固定 batch size = 4（按你的要求写死；如果你想做成参数，把 default=4 即可）
    parser.add_argument("--batch_size", type=int, default=4, help="vLLM batch size")

    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    json_file = Path(args.json_file)
    output_path = Path(args.output_json_path)

    # 1) 初始化模型
    model_path = args.model_path
    processor = AutoProcessor.from_pretrained(model_path)

    llm = LLM(
        model=model_path,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        # 如果你之前遇到 Qwen3-VL 的 mm profiling 报错，可打开下面两行之一：
        trust_remote_code=True,
        # skip_mm_profiling=True,
        # limit_mm_per_prompt={"image": 1, "video": 0},
    )

    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    # 2) 读取输入数据
    with json_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Input json must be a list, got {type(data)}")

    # 3) 断点续跑：读取已有输出，构建 done set
    out_put = safe_load_json_list(output_path)
    done_keys = set()
    for e in out_put:
        k = build_done_key(e)
        if k is not None:
            done_keys.add(k)

    def item_key(item: dict):
        rel = item.get("image", None)
        if rel is not None:
            return ("rel", str(rel))
        return ("abs", str(item))

    # 4) batch 推理（batch_size=4）
    skipped = 0
    processed = 0
    batch_size = int(args.batch_size)

    requests = []  # vLLM batch requests: [{"prompt":..., "multi_modal_data":...}, ...]
    metas = []     # 保存每条 request 对应的信息，用于回写 out_put & done_keys

    def flush_batch():
        """把当前 requests/metas 送入 vLLM 推理，并逐条写入 out_put + 落盘。"""
        nonlocal processed, requests, metas, out_put, done_keys

        if not requests:
            return

        try:
            outputs = llm.generate(requests, sampling_params=sampling_params)

            # outputs 与 requests 同长度、同顺序
            for out, meta in zip(outputs, metas):
                k_i, rel_image_i, image_path_i, question_i, gt_i, type_i, location_i = meta
                result_text = out.outputs[0].text

                record = {
                    "rel_image": str(rel_image_i),
                    "image": str(image_path_i),
                    "question": question_i,
                    "predict": result_text,
                    "answer": gt_i,
                    "type": type_i,
                    "location": location_i,
                    "status": "ok",
                }
                out_put.append(record)
                done_keys.add(k_i)
                processed += 1

        except Exception as e:
            # 如果整批推理失败：为本批中每个样本写 error 记录，保证可续跑
            for meta in metas:
                k_i, rel_image_i, image_path_i, question_i, gt_i, type_i, location_i = meta
                record = {
                    "rel_image": str(rel_image_i),
                    "image": str(image_path_i),
                    "question": question_i,
                    "predict": "",
                    "answer": gt_i,
                    "type": type_i,
                    "location": location_i,
                    "status": "error",
                    "error": repr(e),
                }
                out_put.append(record)
                done_keys.add(k_i)
                processed += 1

        # 批次结束后立刻落盘（断点恢复靠它）
        atomic_write_json(output_path, out_put)

        # 清空 batch 缓冲
        requests.clear()
        metas.clear()

    for item in tqdm(data, desc=f"Inferencing(bs={batch_size})"):
        k = item_key(item)
        if k in done_keys:
            skipped += 1
            continue

        rel_image = item["image"]
        image_path = base_dir / rel_image
        question = item["question"]
        gt = item.get("answer", None)
        type_gt = item.get("type", None)
        location_gt = item.get("location", None)


        # 解析类别先验
        big_class, obj_class = extract_object_category(rel_image)
        # print("当前的大类名称：" + big_class + "当前的小类名称" + obj_class)
        normal_description = ""
        # 添加逻辑异常描述
        if big_class == "Test_Logical": 
            
            if obj_class == "cable":
                normal_description = "The image shows a large cable in cross section, containing three conductors arranged tightly in a triangular configuration. The upper conductor is yellow-green, the lower-left conductor is light blue, and the lower-right conductor is brown. Each conductor is filled internally with copper strands."
                print("当前的obj类别对应的description：" + normal_description)
            elif obj_class == "juice_bottle":
                normal_description = "Two labels are attached to the front of the bottle, one on the upper part and one on the lower part. The upper label features a fruit image, indicating the type of juice contained in the bottle. The lower label displays the text \"100% Juice.\" Both labels are mandatory: neither may be missing, their positions must not be swapped, and there must be no missing elements or any label misalignment. The bottle must be filled with the juice corresponding to the indicated fruit, filled from the bottom up to half of the bottle neck. The bottle must not be empty, underfilled, overfilled, or filled with an incorrect type of juice."
                print("当前的obj类别对应的description：" + normal_description)
            elif obj_class == "pushpins":
                normal_description = "It is divided into a total of 3 × 5 cells, with each cell separated by plastic acrylic panels. Each cell contains one and only one push pin—no more and no less."
                print("当前的obj类别对应的description：" + normal_description)
            elif obj_class == "screw_bag":
                normal_description = "The quantities of bolts, nuts, and washers in the bag must be consistent, with two of each. The two bolts must be of different lengths, one long and one short."
                print("当前的obj类别对应的description：" + normal_description)
            elif obj_class == "transistor":
                normal_description = "There is one and only one transistor in the image. The upper part of the transistor is a black cube, and below it are three metal leads inserted into holes in the background. The transistor is placed vertically, with the black cube on top and the metal leads at the bottom, with no tilt."
                print("当前的obj类别对应的description：" + normal_description)
                
        # 定义新增的提示词后缀
        if normal_description == "":
            messages = [
                {"role": "system", "content": "You are an expert in industrial visual anomaly detection."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(image_path)},
                        {"type": "text", "text": question},
                        {
                            "type": "text",
                            "text": (
                                "If you find anomalies in the test image, structure your response with the following format:\n"
                                "<think>[Your process of observation and reasoning is here]</think>\n"
                                "<rethink>[Compare your initial thought with visual evidence, the image. Step A: Evaluate anomaly presence. Step B: Explain using type definitions and image features. Step C: State final decision to keep or revise.]</rethink>\n"
                                "<location>[x1,y1,x2,y2]</location>\n"
                                "where x1,y1,x2,y2 are NORMALIZED to [0,1] (not pixel coordinates),"
                                "(x1,y1) is top-left, (x2,y2) is bottom-right, and x1<x2, y1<y2."
                                "<type>[ONE label chosen from the predefined anomaly list]</type>\n"
                                "<answer>yes</answer>\n\n"
                                "If no anomalies are detected in the test image, structure your response with the following format:\n"
                                "<think>[Your process of observation and reasoning is here]</think>\n"
                                "<rethink>[Reflect on initial reasoning. Explain why the object is intact and logically consistent. Step A: Evaluate whether the base answer is correct or incorrect in the dimension of whether it is abnormal. Step B: Explain why using type definition + image features (if there is an anomaly, refer to the type definition; for normal images, explain intact structure, continuous surface, no logical errors). Step C: Explain the decision directions that need to be retained/modified (retaining/adjusting the anomaly decision and defect type)]</rethink>\n"
                                "<answer>no</answer>\n\n"
                                "Location requirements:\n"
                                "- <location> must be a single normalized bounding box in [0,1] with the format x1,y1,x2,y2.\n"
                                "- (x1,y1) is the TOP-LEFT corner and (x2,y2) is the BOTTOM-RIGHT corner.\n"
                                "- Ensure x1 < x2 and y1 < y2.\n\n"
                                "Rethink requirements:\n"
                                "- Generate a short reflection (at most 70 words) after <think> and before other tags.\n"
                                "- Focus on whether the structure/surface/logic is intact or broken.\n\n"
                                "Type requirements:\n"
                                "- <type> must be EXACTLY ONE label selected from the following list (use leaf labels only, do not invent new labels):\n"
                                "discontinuity; indentation; deviation; pitting; dent; irregularity; roughness; protrusion; "
                                "corrosion; moisture; oxidation corrosion; rusty; tear; scratch; abrasion; scrape; scuff; bent; warping; distortion; broken; breakage; crack; "
                                "gap; fracture; fragmentation; hole; peeling; delamination; debris; contamination; foreign object intrusion; component misalignment; displacement; component missing; quantity errors; "
                                "wrong combination; layout error; assembly error; size errors; color error.\n\n"
                                "Output constraints:\n"
                                "- Output ONLY the tags shown above. Do NOT include any extra text outside the tags.\n"
                            ),
                        },
                    ],
                },
            ]
        else:
            messages = [
                {"role": "system", "content": "You are an expert in industrial visual anomaly detection."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(image_path)},
                        {"type": "text", "text": question},
                        {
                            "type": "text",
                            "text": (
                                "If you find anomalies in the test image, structure your response with the following format:\n"
                                "<think>[Your process of observation and reasoning is here]</think>\n"
                                "<rethink>[Compare your initial thought with visual evidence, the image. Step A: Evaluate anomaly presence. Step B: Explain using type definitions and image features. Step C: State final decision to keep or revise.]</rethink>\n"
                                "<location>[x1,y1,x2,y2]</location>\n"
                                "where x1,y1,x2,y2 are NORMALIZED to [0,1] (not pixel coordinates),"
                                "(x1,y1) is top-left, (x2,y2) is bottom-right, and x1<x2, y1<y2."
                                "<type>[ONE label chosen from the predefined anomaly list]</type>\n"
                                "<answer>yes</answer>\n\n"
                                "If no anomalies are detected in the test image, structure your response with the following format:\n"
                                "<think>[Your process of observation and reasoning is here]</think>\n"
                                "<rethink>[Reflect on initial reasoning. Explain why the object is intact and logically consistent. Step A: Evaluate whether the base answer is correct or incorrect in the dimension of whether it is abnormal. Step B: Explain why using type definition + image features (if there is an anomaly, refer to the type definition; for normal images, explain intact structure, continuous surface, no logical errors). Step C: Explain the decision directions that need to be retained/modified (retaining/adjusting the anomaly decision and defect type)]</rethink>\n"
                                "<answer>no</answer>\n\n"
                                "Location requirements:\n"
                                "- <location> must be a single normalized bounding box in [0,1] with the format x1,y1,x2,y2.\n"
                                "- (x1,y1) is the TOP-LEFT corner and (x2,y2) is the BOTTOM-RIGHT corner.\n"
                                "- Ensure x1 < x2 and y1 < y2.\n\n"
                                "Rethink requirements:\n"
                                "- Generate a short reflection (at most 70 words) after <think> and before other tags.\n"
                                "- Focus on whether the structure/surface/logic is intact or broken.\n\n"
                                "Type requirements:\n"
                                "- <type> must be EXACTLY ONE label selected from the following list (use leaf labels only, do not invent new labels):\n"
                                "discontinuity; indentation; deviation; pitting; dent; irregularity; roughness; protrusion; "
                                "corrosion; moisture; oxidation corrosion; rusty; tear; scratch; abrasion; scrape; scuff; bent; warping; distortion; broken; breakage; crack; "
                                "gap; fracture; fragmentation; hole; peeling; delamination; debris; contamination; foreign object intrusion; component misalignment; displacement; component missing; quantity errors; "
                                "wrong combination; layout error; assembly error; size errors; color error.\n\n"
                                "Output constraints:\n"
                                "- Output ONLY the tags shown above. Do NOT include any extra text outside the tags.\n"
                            ),
                        },
                        {"type": "text", "text": "Normal scene description (for reference only):" + normal_description},
                    ],
                },
            ]
        

        # 构造该样本的 prompt + mm_data
        # 这里如果单条就报错，会直接写 error 并继续，不让一条坏样本拖垮整批
        try:
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, _ = process_vision_info(messages)
            mm_data = {"image": image_inputs} if image_inputs else {}

            requests.append({"prompt": prompt, "multi_modal_data": mm_data})
            metas.append((k, rel_image, image_path, question, gt, type_gt, location_gt))

        except Exception as e:
            record = {
                "rel_image": str(rel_image),
                "image": str(image_path),
                "question": question,
                "predict": "",
                "answer": gt,
                "type": type_gt,
                "location": location_gt,
                "status": "error",
                "error": repr(e),
            }
            out_put.append(record)
            done_keys.add(k)
            processed += 1
            atomic_write_json(output_path, out_put)
            continue

        # 满 batch 就 flush
        if len(requests) >= batch_size:
            flush_batch()

    # 处理最后不足一个 batch 的残余
    flush_batch()

    print(f"[Done] total={len(data)}  skipped(already_done)={skipped}  newly_processed={processed}")
    print(f"[Saved] {output_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from tqdm import tqdm
import time
import os
import sys

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

from tools.parsers import load_samples
from tools.metrics import compute_metrics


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

def evaluate_and_save_metrics(pred_json_path: Path, args):
    """
    读取 pred_json_path（就是 output json），计算指标并写入同名 txt。
    e.g. xxx.json -> xxx.txt
    """
    import sys
    PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)

    # --- metrics eval (your project) ---
    from tools.parsers import load_samples
    from tools.metrics import compute_metrics

    txt_path = pred_json_path.with_suffix(".txt")

    samples = load_samples(str(pred_json_path))
    res = compute_metrics(
        samples=samples,
        iou_thr=args.iou_thr,
        tau=args.tau,
        fuzzy_threshold=args.fuzzy_threshold,
    )

    lines = []
    lines.append("===== Metrics =====")
    lines.append(f"num_samples         : {res.num_samples}")
    lines.append(f"num_anomaly (gt=yes): {res.num_anomaly}")
    lines.append(f"answer_acc          : {res.answer_acc:.4f}")
    lines.append(f"answer_bal_acc      : {res.answer_bal_acc:.4f}")
    lines.append(f"type_hard_micro_f1  : {res.type_hard_micro_f1:.4f}")
    lines.append(f"loc_hard_micro_f1   : {res.loc_hard_micro_f1:.4f}")
    lines.append(f"iou_thr             : {res.iou_thr:.2f}")
    lines.append(f"tau                 : {args.tau:.2f}")
    lines.append(f"fuzzy_threshold     : {args.fuzzy_threshold:.2f}")

    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Metrics Saved] {txt_path}")


# -------------------- main --------------------

def main():
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from qwen_vl_utils import process_vision_info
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
        default=f"{PROJECT_ROOT}/final_model/BaseModel/Qwen3-VL-4B-Instruct",
        help="Qwen VL 模型路径",
    )
    parser.add_argument("--tp", type=int, default=1, help="tensor_parallel_size")
    parser.add_argument("--max_model_len", type=int, default=8192, help="max_model_len")
    parser.add_argument("--gpu_mem_util", type=float, default=0.90, help="gpu_memory_utilization")
    parser.add_argument("--max_tokens", type=int, default=8192, help="max new tokens")
    parser.add_argument("--temperature", type=float, default=0.8, help="temperature")

    # 固定 batch size = 4（按你的要求写死；如果你想做成参数，把 default=4 即可）
    parser.add_argument("--batch_size", type=int, default=4, help="vLLM batch size")
    parser.add_argument("--iou_thr", type=float, default=0.3)
    parser.add_argument("--tau", type=float, default=0.6)
    parser.add_argument("--fuzzy_threshold", type=float, default=0.7)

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
        # trust_remote_code=True,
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
                            "<location>[x1,y1,x2,y2]</location>\n"
                            "where x1,y1,x2,y2 are NORMALIZED to [0,1] (not pixel coordinates),"
                            "(x1,y1) is top-left, (x2,y2) is bottom-right, and x1<x2, y1<y2."
                            "<type>[ONE label chosen from the predefined anomaly list]</type>\n"
                            "<answer>yes</answer>\n\n"
                            "If no anomalies are detected in the test image, structure your response with the following format:\n"
                            "<think>[Your process of observation and reasoning is here]</think>\n"
                            "<answer>no</answer>\n\n"
                            "Location requirements:\n"
                            "- <location> must be a single normalized bounding box in [0,1] with the format x1,y1,x2,y2.\n"
                            "- (x1,y1) is the TOP-LEFT corner and (x2,y2) is the BOTTOM-RIGHT corner.\n"
                            "- Ensure x1 < x2 and y1 < y2.\n\n"
                            "Type requirements:\n"
                            "- <type> must be EXACTLY ONE label selected from the following list (use leaf labels only, do not invent new labels):\n"
                            "debris; contamination; foreign object intrusion; discontinuity; indentation; deviation; pitting; dent; irregularity; roughness; protrusion; "
                            "corrosion; moisture; oxidation corrosion; rusty; tear; scratch; abrasion; scrape; scuff; bent; warping; distortion; broken; breakage; crack; "
                            "gap; fracture; fragmentation; hole; peeling; delamination; component misalignment; displacement; component missing; quantity errors; "
                            "wrong combination; layout error; assembly error; size errors; color error.\n\n"
                            "Output constraints:\n"
                            "- Output ONLY the tags shown above. Do NOT include any extra text outside the tags.\n"
                        ),
                    },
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

    finished = (skipped + processed) == len(data)

    print(f"[Done] total={len(data)}  skipped(already_done)={skipped}  newly_processed={processed}")
    print(f"[Saved] {output_path}")

    # 如果本次运行已经覆盖完全部样本（含断点续跑跳过的），则计算指标并保存到同名 txt
    if finished:
        try:
            evaluate_and_save_metrics(output_path, args)
        except Exception as e:
            print(f"[Warn] Finished but metric evaluation failed: {repr(e)}")


if __name__ == "__main__":
    main()


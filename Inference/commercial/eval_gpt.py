#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import base64
import json
from pathlib import Path
from tqdm import tqdm
import time
import os
from typing import Tuple
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
import io


PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

from tools.parsers import load_samples
from tools.metrics import compute_metrics
from openai import OpenAI


# -------------------- IO utils --------------------

def safe_load_json_list(path: Path):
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
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def build_done_key(entry: dict):
    if isinstance(entry, dict):
        if entry.get("rel_image"):
            return ("rel", str(entry["rel_image"]))
        if entry.get("image"):
            return ("abs", str(entry["image"]))
    return None


def extract_object_category(image_rel: str) -> Tuple[str, str]:
    prefix = str(Path(PROJECT_ROOT) / "M3-AD-FT") + "/"
    image_rel = image_rel[len(prefix):] if image_rel.startswith(prefix) else image_rel

    if not image_rel:
        return "", ""

    parts = os.path.normpath(image_rel).split(os.sep)
    big_class = parts[0] if len(parts) >= 1 else ""
    obj_class = parts[1] if len(parts) >= 2 else ""
    return big_class, obj_class


def evaluate_and_save_metrics(pred_json_path: Path, args):
    import sys
    PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)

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


# -------------------- OpenAI inference utils --------------------

def image_to_data_url_strict_png(img_path: Path) -> str:
    # 仅修复：suffix 是 .png 但真实格式是 BMP
    if img_path.suffix.lower() == ".png":
        with Image.open(img_path) as im:
            if (im.format or "").upper() == "BMP":
                buf = io.BytesIO()
                im.convert("RGB").save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                return f"data:image/png;base64,{b64}"

    # 其他情况：保持原逻辑（不动）
    suffix = img_path.suffix.lower().lstrip(".")
    if suffix == "jpg":
        mime = "image/jpeg"
    elif suffix in ("jpeg", "png", "webp", "gif"):
        mime = f"image/{suffix}"
    else:
        mime = "image/png"
    b64 = base64.b64encode(img_path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{b64}"

def build_prompt_text(question: str, normal_description: str) -> str:
    base = (
        f"{question}\n\n"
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
        "discontinuity; indentation; deviation; pitting; dent; irregularity; roughness; protrusion; "
        "corrosion; moisture; oxidation corrosion; debris; contamination; foreign object intrusion; rusty; tear; scratch; abrasion; scrape; scuff; bent; warping; distortion; broken; breakage; crack; "
        "gap; fracture; fragmentation; hole; peeling; delamination; component misalignment; displacement; component missing; quantity errors; "
        "wrong combination; layout error; assembly error; size errors; color error.\n\n"
        "Output constraints:\n"
        "- Output ONLY the tags shown above. Do NOT include any extra text outside the tags.\n"
    )

    if normal_description:
        base += f"\nNormal scene description (for reference only): {normal_description}\n"
    return base


def openai_single_call(model: str, img_path: Path, question: str, normal_description: str, max_tokens: int) -> str:
    """
    单样本 OpenAI 调用（Responses API）。
    """
    from openai import OpenAI

    client_kwargs = {"api_key": os.environ["OPENAI_API_KEY"]}
    if os.getenv("OPENAI_BASE_URL"):
        client_kwargs["base_url"] = os.environ["OPENAI_BASE_URL"]
    client = OpenAI(**client_kwargs)

    data_url = image_to_data_url_strict_png(img_path)
    prompt_text = build_prompt_text(question, normal_description)

    # Responses API: input 支持 text + image 混合:contentReference[oaicite:3]{index=3}
    resp = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": "You are an expert in industrial visual anomaly detection."
            },
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": data_url},
                    {"type": "input_text", "text": prompt_text},
                ],
            },
        ],
        # temperature=temperature,
        max_output_tokens=max_tokens,
    )

    # SDK 会把文本聚合在 output_text（如果没有该属性，就从 output 里拼一下）
    if hasattr(resp, "output_text") and resp.output_text:
        return resp.output_text

    # 兜底解析（不同 SDK 版本字段可能略有差异）
    out_text = []
    try:
        for item in resp.output:
            for c in getattr(item, "content", []) or []:
                if getattr(c, "type", None) in ("output_text", "text"):
                    out_text.append(getattr(c, "text", ""))
    except Exception:
        pass
    return "".join(out_text).strip()


# -------------------- main --------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--json_file",
        type=str,
        default=f"{PROJECT_ROOT}/M3-AD-Bench/Test_Workpieces/Test_Workpieces.json",
    )
    parser.add_argument(
        "--output_json_path",
        type=str,
        default=f"{PROJECT_ROOT}/outputs/Test_Workpieces_results.json",
    )
    parser.add_argument(
        "--base_dir",
        type=str,
        default=f"{PROJECT_ROOT}/M3-AD-Bench",
    )

    # ✅ OpenAI 模型名（建议先用便宜的做对齐测试）
    # 例如：gpt-4o-mini / gpt-4.1-mini 都支持图像输入:contentReference[oaicite:4]{index=4}
    parser.add_argument("--openai_model", type=str, default="gpt-5-nano")

    parser.add_argument("--max_tokens", type=int, default=2048, help="max output tokens")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--batch_size", type=int, default=4, help="并发请求数（线程池）")

    parser.add_argument("--iou_thr", type=float, default=0.3)
    parser.add_argument("--tau", type=float, default=0.6)
    parser.add_argument("--fuzzy_threshold", type=float, default=0.7)

    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    json_file = Path(args.json_file)
    output_path = Path(args.output_json_path)

    # 读输入数据
    with json_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Input json must be a list, got {type(data)}")

    # 断点续跑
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

    skipped = 0
    processed = 0
    batch_size = int(args.batch_size)

    batch_items = []  # 存 meta，凑 batch 后并发跑

    def run_one(meta):
        """
        线程池 worker：返回 (meta, result_text or exception)
        """
        (k_i, rel_image_i, image_path_i, question_i, gt_i, type_i, location_i, normal_desc_i) = meta
        try:
            txt = openai_single_call(
                model=args.openai_model,
                img_path=image_path_i,
                question=question_i,
                normal_description=normal_desc_i,
                # temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            return meta, txt, None
        except Exception as e:
            return meta, "", e

    def flush_batch():
        nonlocal processed, out_put, done_keys, batch_items
        if not batch_items:
            return

        with ThreadPoolExecutor(max_workers=batch_size) as ex:
            futures = [ex.submit(run_one, m) for m in batch_items]
            for fut in as_completed(futures):
                meta, result_text, err = fut.result()
                k_i, rel_image_i, image_path_i, question_i, gt_i, type_i, location_i, normal_desc_i = meta

                if err is None:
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
                else:
                    record = {
                        "rel_image": str(rel_image_i),
                        "image": str(image_path_i),
                        "question": question_i,
                        "predict": "",
                        "answer": gt_i,
                        "type": type_i,
                        "location": location_i,
                        "status": "error",
                        "error": repr(err),
                    }

                out_put.append(record)
                done_keys.add(k_i)
                processed += 1

        atomic_write_json(output_path, out_put)
        batch_items = []

    for item in tqdm(data, desc=f"Inferencing(OpenAI, bs={batch_size})"):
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

        # 类别先验
        big_class, obj_class = extract_object_category(rel_image)
        normal_description = ""

        if big_class == "Test_Logical":
            if obj_class == "cable":
                normal_description = (
                    "The image shows a large cable in cross section, containing three conductors arranged tightly "
                    "in a triangular configuration. The upper conductor is yellow-green, the lower-left conductor "
                    "is light blue, and the lower-right conductor is brown. Each conductor is filled internally with copper strands."
                )
            elif obj_class == "juice_bottle":
                normal_description = (
                    "Two labels are attached to the front of the bottle, one on the upper part and one on the lower part. "
                    "The upper label features a fruit image, indicating the type of juice contained in the bottle. "
                    "The lower label displays the text \"100% Juice.\" Both labels are mandatory: neither may be missing, "
                    "their positions must not be swapped, and there must be no missing elements or any label misalignment. "
                    "The bottle must be filled with the juice corresponding to the indicated fruit, filled from the bottom "
                    "up to half of the bottle neck. The bottle must not be empty, underfilled, overfilled, or filled with an incorrect type of juice."
                )
            elif obj_class == "pushpins":
                normal_description = (
                    "It is divided into a total of 3 × 5 cells, with each cell separated by plastic acrylic panels. "
                    "Each cell contains one and only one push pin—no more and no less."
                )
            elif obj_class == "screw_bag":
                normal_description = (
                    "The quantities of bolts, nuts, and washers in the bag must be consistent, with two of each. "
                    "The two bolts must be of different lengths, one long and one short."
                )
            elif obj_class == "transistor":
                normal_description = (
                    "There is one and only one transistor in the image. The upper part of the transistor is a black cube, "
                    "and below it are three metal leads inserted into holes in the background. The transistor is placed vertically, "
                    "with the black cube on top and the metal leads at the bottom, with no tilt."
                )

        # 组 batch meta
        meta = (k, rel_image, image_path, question, gt, type_gt, location_gt, normal_description)
        batch_items.append(meta)

        if len(batch_items) >= batch_size:
            flush_batch()

    flush_batch()

    finished = (skipped + processed) == len(data)

    print(f"[Done] total={len(data)}  skipped(already_done)={skipped}  newly_processed={processed}")
    print(f"[Saved] {output_path}")

    if finished:
        try:
            evaluate_and_save_metrics(output_path, args)
        except Exception as e:
            print(f"[Warn] Finished but metric evaluation failed: {repr(e)}")


if __name__ == "__main__":
    main()

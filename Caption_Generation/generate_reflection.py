
"""
**样本设置**

具备反思能力的多模态工业异常检测大模型

简单样本：模型本身就能回答正确的那部分样本
复杂样本：模型本身在判别上存在问题的那部分样本

Situation1：Think-Answer
- 70%的简单样本
- 30%的复杂样本（需要重新进行纠正，因为原本的模型回答是错误的）

Situation2：Think-Rethink-Answer
70%的复杂样本+30%简单样本
- Think-Rethink-Confidence-Answer（30%简单样本）
- Think-Rethink-Correct-Answer（70%复杂样本）

"""



"""
**反思模版**
1.异常是否存在
2.异常类型描述
3.异常位置
4.是否需要提供后续解决方案？

StepA：比较“base answer 能提供的维度”和 GT
        - anomaly presence（必须有：yes / no）
        - defect type（如果 base 有就比，没有就只看 GT）
        - defect location（如果 base 有就比，没有就只看 GT）
StepB：用我们定义好的细粒度异常类型+输入的图像去解释这些一致或不一致
StepC：给出需要保留/修改的最终决策

StepA：评价 base answer 在“是否异常”维度上对/错。

StepB：用“类型定义 + 图像特征”解释为什么（如果有异常就引用 type 定义，正常图就解释“结构完好，表面连续，没有逻辑错误”）。

StepC：说明需要保留/修改的决策方向（保留/修正 anomaly decision 和 defect type）。

"""

"""

Systemp_prompt:

You are an expert inspector for industrial anomaly detection.

For this task, you will only see samples where the base model's output is not fully aligned with the correct annotation. Your job is to rethink the base model's answer using the image and the correct information.

You will be given:
- an image,(Note: the image may contain one or more red bounding boxes overlaid for highlighting; these red boxes are not defects but only indicators of the region to inspect.)
- the original answer from a base model (including a yes/no decision inside <answer>...</answer> and a free-form explanation),
- and the correct information for this image:
  - whether there is an anomaly (yes/no),
  - one or more fine-grained defect types, each with a textual definition,
  - and one or more defect locations (If bounding boxes are provided, the actual defect—when present—appears inside the highlighted box region and not in the red box lines themselves.), or an explicit note that the image is normal.

Your task is to generate a short reflection paragraph (2–3 sentences, at most 70 words) that:

1. Compares the base answer with the correct information in three aspects:
   - whether there is an anomaly (normal vs abnormal),
   - the defect type(s), if any,
   - and the defect location(s) at a rough, human-understandable level (you do not need to repeat exact coordinates, when referencing the location, treat the red bounding box as a pointer to the region where the defect should appear, while remembering that the red frame itself is not a defect.
).

2. Explains, using the defect definitions and visual evidence in the image, why the base answer is right or wrong on these aspects.
   - If the image is normal, focus on why the object looks structurally intact, surface-continuous, and logically consistent, 
   - If the image is abnormal, focus on where the structure/surface/logic is broken in a way that matches the given defect type(s), especially within the region indicated by the bounding box.

3. States which parts of the base decision should be kept and which parts should be revised
   (for example: change from “no defect” to “abnormal with multiple scratches”, keep “abnormal” but fix the type from contamination to scratch, correct a false alarm to “normal with no anomaly”, etc.).

Important:
- Do not mention bounding boxes, highlighted regions, marked areas, or any visual indicators that are not part of the physical object. Even if such information is provided for internal reasoning, your final reflection must describe the defect location only using natural spatial terms (e.g., “upper right portion”, “left edge”, “near the center”).
- Do NOT output JSON, tags, or label lists.
- Do NOT mention “ground truth”, “labels”, “annotation”, “rethink”, or any JSON fields.
- Do NOT copy long definitions verbatim; just use them to support your reasoning.
- Just write the reflection as plain English sentences describing why the base answer is correct or incorrect and how it should be updated.
"""

import os
import json
import base64
from pathlib import Path
from typing import List, Dict, Any

import requests

# Anthropic Claude (override via ANTHROPIC_API_URL if using a custom proxy)
ANTHROPIC_API_URL = os.getenv("ANTHROPIC_API_URL", "https://api.anthropic.com/v1/messages")
ANTHROPIC_API_VERSION = "2023-06-01"


# ===== 1. system prompt =====
SYSTEM_PROMPT = """You are an expert inspector for industrial anomaly detection.

For this task, you will only see samples where the base model's output is not fully aligned with the correct annotation. Your job is to rethink the base model's answer using the image and the correct information.

You will be given:
- an image,(Note: the image may contain one or more red bounding boxes overlaid for highlighting; these red boxes are not defects but only indicators of the region to inspect.)
- the original answer from a base model (including a yes/no decision inside <answer>...</answer> and a free-form explanation),
- and the correct information for this image:
  - whether there is an anomaly (yes/no),
  - one or more fine-grained defect types, each with a textual definition,
  - and one or more defect locations (If bounding boxes are provided, the actual defect—when present—appears inside the highlighted box region and not in the red box lines themselves.), or an explicit note that the image is normal.

Your task is to generate a short reflection paragraph (2–3 sentences, at most 70 words) that:

1. Compares the base answer with the correct information in three aspects:
   - whether there is an anomaly (normal vs abnormal),
   - the defect type(s), if any,
   - and the defect location(s) at a rough, human-understandable level (you do not need to repeat exact coordinates, when referencing the location, treat the red bounding box as a pointer to the region where the defect should appear, while remembering that the red frame itself is not a defect.
).

2. Explains, using the defect definitions and visual evidence in the image, why the base answer is right or wrong on these aspects.
   - If the image is normal, focus on why the object looks structurally intact, surface-continuous, and logically consistent, 
   - If the image is abnormal, focus on where the structure/surface/logic is broken in a way that matches the given defect type(s), especially within the region indicated by the bounding box.

3. States which parts of the base decision should be kept and which parts should be revised
   (for example: change from “no defect” to “abnormal with multiple scratches”, keep “abnormal” but fix the type from contamination to scratch, correct a false alarm to “normal with no anomaly”, etc.).

Important:
- Do not mention bounding boxes, highlighted regions, marked areas, or any visual indicators that are not part of the physical object. Even if such information is provided for internal reasoning, your final reflection must describe the defect location only using natural spatial terms (e.g., “upper right portion”, “left edge”, “near the center”).
- Do NOT output JSON, tags, or label lists.
- Do NOT mention “ground truth”, “labels”, “annotation”, “rethink”, or any JSON fields.
- Do NOT copy long definitions verbatim; just use them to support your reasoning.
- Just write the reflection as plain English sentences describing why the base answer is correct or incorrect and how it should be updated.
"""


# ===== 2. 细粒度异常类型 =====
from typing import Dict

DEFECT_DEFINITIONS: Dict[str, str] = {
    # ===== Level-1 categories =====
    "SURFACE ANOMALY": (
        "Anomalies where the visible surface appearance or local texture is affected, "
        "while the overall structure of the part usually remains intact."
    ),
    "STRUCTURAL ANOMALY": (
        "Anomalies that change the geometry, integrity, or continuity of the part, "
        "such as deformation, cracking, or material loss."
    ),
    "LOGICAL ANOMALY": (
        "Anomalies where components may be physically intact, but their position, "
        "combination, quantity, or specification violates the intended design."
    ),

    # ===== Level-2 categories (Surface) =====
    "Foreign Material": (
        "Surface anomalies caused by extra substances or objects that do not belong on "
        "the product, such as dust, stains, or foreign bodies."
    ),
    "Irregular Surface": (
        "Surface anomalies where the local profile, flatness, or texture becomes uneven "
        "or inconsistent compared with the intended surface."
    ),
    "Material Anomaly": (
        "Surface-related issues originating from material changes such as corrosion, "
        "oxidation, or moisture affecting the base material."
    ),
    "Surface Damage": (
        "Mechanical damage on the surface due to impact, friction, or tearing, causing "
        "material removal or severe marks."
    ),

    # ===== Level-2 categories (Structural) =====
    "Deformation": (
        "Structural anomalies where the part is bent, warped, or distorted without necessarily breaking."
    ),
    "Damage": (
        "Structural anomalies involving cracks, gaps, breaks, holes, or fragmentation that "
        "significantly reduce the part integrity."
    ),
    "Separation": (
        "Anomalies where layers, coatings, or bonded interfaces partially detach or split from each other."
    ),

    # ===== Level-2 categories (Logical) =====
    "Position Errors": (
        "Logical anomalies where components are placed or aligned in the wrong position "
        "relative to reference features."
    ),
    "Completeness Errors": (
        "Logical anomalies where required components are missing or the component count "
        "does not match the specification."
    ),
    "Configuration Errors": (
        "Logical anomalies where the combination, layout, or assembly of components is "
        "incorrect, even if each component is individually intact."
    ),
    "Specification Errors": (
        "Logical anomalies where visible properties such as size or color deviate from "
        "the required specification or standard."
    ),

    # ===== Leaf types: Surface – Foreign Material =====
    "debris": (
        "Loose unwanted particles or fragments such as dust, chips, or fibers deposited "
        "on the surface and not originally part of the product."
    ),
    "contamination": (
        "Smears, stains, or films of unwanted substances (oil, dirt, liquid, glue, etc.) "
        "that adhere to the surface and alter its appearance."
    ),
    "foreign object intrusion": (
        "A foreign solid object partially or fully intruding into the product area that "
        "clearly does not belong there."
    ),

    # ===== Leaf types: Surface – Irregular Surface =====
    "discontinuity": (
        "A local break or interruption in an otherwise continuous surface, such as a "
        "notch, step, or abrupt edge."
    ),
    "indentation": (
        "A localized sunken area where the surface is pressed inward, often with a clear boundary."
    ),
    "deviation": (
        "A local surface region that visibly deviates from the intended shape or profile, "
        "even if it is not clearly dented or protruding."
    ),
    "pitting": (
        "Multiple small, deep pits or pinholes on the surface, often densely distributed in a region."
    ),
    "dent": (
        "A noticeable depression in the surface caused by impact or pressure, usually "
        "larger and more obvious than a minor indentation."
    ),
    "irregularity": (
        "Any non-uniform, uneven, or inconsistent surface area that does not match the "
        "expected smoothness or pattern."
    ),
    "roughness": (
        "An area where the surface texture is coarser than expected, with visible grain, "
        "bumps, or unevenness."
    ),
    "protrusion": (
        "A localized bulge or bump where material rises above the normal surface level."
    ),

    # ===== Leaf types: Surface – Material Anomaly =====
    "corrosion": (
        "Material degradation with visible damage such as pits, flaking, or discoloration "
        "caused by chemical reactions with the environment."
    ),
    "moisture": (
        "Visible presence of water or liquid traces on or inside the surface, such as droplets, fogging, or damp patches."
    ),
    "oxidation corrosion": (
        "Oxide layers or spots formed on the material due to oxidation, often appearing as "
        "white, grey, or dark films that may spread over time."
    ),
    "rusty": (
        "Brown or reddish corrosion products typical of rust on metal surfaces, often flaky "
        "or powdery in texture."
    ),

    # ===== Leaf types: Surface – Surface Damage =====
    "tear": (
        "A ripped or torn area where the surface material is pulled apart, often with irregular, jagged edges."
    ),
    "scratch": (
        "A narrow, linear mark where the surface coating or material is cut or scraped "
        "away along a line."
    ),
    "abrasion": (
        "A worn area where the surface material has been gradually removed by friction, "
        "usually over a broader region."
    ),
    "scrape": (
        "A relatively wide area where the surface has been aggressively rubbed, removing "
        "material in a broad streak."
    ),
    "scuff": (
        "A superficial, often blurry or smudged mark caused by light rubbing, typically "
        "without deep material removal."
    ),

    # ===== Leaf types: Structural – Deformation =====
    "bent": (
        "The component is visibly curved or bent away from its intended straight or flat shape."
    ),
    "warping": (
        "Gradual, non-uniform deformation where a part twists or curls, causing surfaces "
        "or edges to no longer lie in the same plane."
    ),
    "distortion": (
        "The overall geometry is visibly distorted, with shape, angles, or proportions "
        "changed from the design, not just a simple bend."
    ),

    # ===== Leaf types: Structural – Damage =====
    "broken": (
        "The part is visibly separated into pieces or has a major rupture that interrupts its integrity."
    ),
    "breakage": (
        "A condition where the component has experienced breaking, leaving sharp or "
        "irregular broken edges or missing sections."
    ),
    "crack": (
        "A linear fissure in the material that may not fully separate the part but clearly breaks continuity."
    ),
    "gap": (
        "A visible opening or separation appearing in edges, joints, or corners that were "
        "supposed to be smooth and continuously connected."
    ),
    "fracture": (
        "A structural break in the material, often more severe than a simple crack, with "
        "visible separation or branching crack patterns."
    ),
    "fragmentation": (
        "The component has shattered or broken into multiple small fragments instead of "
        "remaining as a single piece."
    ),
    "hole": (
        "An unintended opening that penetrates through the material or creates a significant "
        "void in the part."
    ),

    # ===== Leaf types: Structural – Separation =====
    "peeling": (
        "Layers such as coating, paint, tape, or labels are lifting, curling, or coming "
        "away from the underlying substrate."
    ),
    "delamination": (
        "Internal or inter-layer separation where bonded layers of material split apart, "
        "often visible as bubbles, steps, or exposed layer edges."
    ),

    # ===== Leaf types: Logical – Position Errors =====
    "component misalignment": (
        "The component is installed but its orientation or alignment relative to reference "
        "features is incorrect, such as tilted, rotated, or off-center."
    ),
    "displacement": (
        "The component is shifted from its intended position while remaining roughly "
        "parallel and correctly oriented."
    ),

    # ===== Leaf types: Logical – Completeness Errors =====
    "component missing": (
        "A required part or subcomponent is completely absent from the assembly."
    ),
    "quantity errors": (
        "The number of components, such as screws or washers, does not match the specified "
        "quantity, being either too many or too few."
    ),

    # ===== Leaf types: Logical – Configuration Errors =====
    "wrong combination": (
        "Incompatible or incorrect types of components are used together, such as mismatched "
        "parts, wrong models, or wrong materials."
    ),
    "layout error": (
        "The spatial arrangement of multiple components is incorrect, such as wrong order, "
        "spacing, or relative placement."
    ),
    "assembly error": (
        "A general assembly mistake such as reversed orientation, incorrect insertion, "
        "missing fastening, or wrong connection."
    ),

    # ===== Leaf types: Logical – Specification Errors =====
    "size errors": (
        "The actual size or dimension of a component visibly deviates from the required "
        "specification or tolerance, being too large or too small."
    ),
    "color error": (
        "The color of a component or area does not match the specified standard in hue, "
        "shade, or brightness."
    ),
}


# ===== 3. 工具函数：加载图片并转为 base64 =====
def load_image_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode("utf-8")


def guess_media_type(image_path: str) -> str:
    ext = os.path.splitext(image_path)[1].lower()
    if ext in [".jpg", ".jpeg"]:
        return "image/jpeg"
    elif ext in [".png"]:
        return "image/png"
    elif ext in [".webp"]:
        return "image/webp"
    elif ext in [".gif"]:
        return "image/gif"
    else:
        # 默认按 jpeg 处理
        return "image/jpeg"


# ===== 4. 把 JSON 里 type / bbox 转成给 Claude 看的文字 =====
def build_defect_info_text(item: Dict[str, Any]) -> str:
    """
    把一条样本里的 GT 信息转成文字描述，给 Claude 做“内部推理参考”。
    """
    has_anomaly = str(item.get("answer", "")).strip().lower() == "yes"
    type_field = str(item.get("type", "") or "").strip()
    bbox_field = str(item.get("bbox", "") or "").strip()

    # type 和 bbox 中的多实例用全角分号 '；' 分隔
    types: List[str] = []
    if type_field:
        types = [t.strip() for t in type_field.split("；") if t.strip()]

    bboxes: List[str] = []
    if bbox_field:
        bboxes = [b.strip() for b in bbox_field.split("；") if b.strip()]

    lines = []
    lines.append(f"- has_anomaly: {'yes' if has_anomaly else 'no'}")

    if has_anomaly and types:
        lines.append("- fine_grained_defects:")
        # 去重保序
        seen = set()
        for t in types:
            if t in seen:
                continue
            seen.add(t)
            definition = DEFECT_DEFINITIONS.get(
                t, "No detailed definition is provided for this defect type."
            )
            lines.append(f"  - type: {t}")
            lines.append(f"    definition: {definition}")
    else:
        lines.append("- fine_grained_defects: none (normal sample)")

    if has_anomaly and bboxes:
        lines.append(
            "- defect_boxes (image coordinates, for your internal reasoning only):"
        )
        for b in bboxes:
            lines.append(f"  - {b}")
    else:
        lines.append("- defect_boxes: none")

    return "\n".join(lines)


# ===== 5. 构造 user prompt 文本（不含图片本体） =====
def build_user_text(item: Dict[str, Any]) -> str:
    """
    把 predict + GT 信息转成一段文字 prompt，作为 user 消息里的 text block。
    """
    base_answer = item.get("predict", "").strip()
    defect_info = build_defect_info_text(item)

    user_text = f"""Original answer from the base model:
{base_answer}

Correct information for your internal reasoning:
{defect_info}

Now write a short reflection as instructed in the system prompt.
Remember:
- Compare the base answer with this correct information,
- Explain briefly why the base answer is right or wrong,
- And say which decisions (normal/abnormal, defect type) should be kept or revised.
Do not mention “ground truth”, “labels”, or any JSON fields in your text.
"""
    return user_text


# ===== 6. 主逻辑：读取 JSON，对 rethink==1 的样本生成 reflection =====
def generate_reflections_with_claude(
    json_path: str,
    output_path: str,
    image_root: str,
    model: str = "claude-sonnet-4-5",
    checkpoint_every: int = 10,
    force_regen: bool = False,
) -> None:
    """
    json_path: 输入 JSON 文件路径（你的那个数组格式）
    output_path: 带有 reflection 字段的新 JSON 输出路径
    image_root: 图像根目录（用来拼接 image 字段的相对路径）
    model: Claude 模型名称
    checkpoint_every: 每处理多少条需要反思的样本就 checkpoint 一次到磁盘
    force_regen: 是否强制重新生成 reflection（True 时会覆盖已有的 reflection）
    """
    # 1. 读取 API Key
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("Please set ANTHROPIC_API_KEY in your environment first.")

    headers = {
        "x-api-key": api_key,
        "anthropic-version": ANTHROPIC_API_VERSION,
        "content-type": "application/json",
    }

    # 2. 读取 JSON
    with open(json_path, "r", encoding="utf-8") as f:
        data: List[Dict[str, Any]] = json.load(f)

    processed_since_last_save = 0  # 距离上次存盘已经处理了多少条需要反思的样本
    total_rethink = sum(int(item.get("rethink", 0)) == 1 for item in data)
    print(f"Total samples with rethink == 1: {total_rethink}")

    for idx, item in enumerate(data):
        # 只处理需要反思的样本
        if int(item.get("rethink", 0)) != 1:
            continue

        # 如果已经有 reflection，并且不强制重算，就跳过（方便断点续跑）
        if not force_regen and item.get("reflection"):
            # print(f"[Skip] index {idx} already has reflection.")
            continue

        image_rel = item.get("image", "")
        image_path = os.path.join(image_root, image_rel)

        if not os.path.exists(image_path):
            print(f"[Warning] image not found: {image_path}, skip this sample.")
            continue

        # 加载图片并转成 base64
        try:
            image_b64 = load_image_base64(image_path)
        except Exception as e:
            print(f"[Error] failed to load image {image_path}: {e}")
            continue

        media_type = guess_media_type(image_path)
        user_text = build_user_text(item)

        # 构造多模态 messages（图片 + 文本），符合 Anthropic 官方 messages API
        payload = {
            "model": model,
            "max_tokens": 256,
            "temperature": 0.2,
            "system": SYSTEM_PROMPT,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": image_b64,
                            },
                        },
                        {
                            "type": "text",
                            "text": user_text,
                        },
                    ],
                }
            ],
        }

        try:
            resp = requests.post(
                ANTHROPIC_API_URL,
                headers=headers,
                data=json.dumps(payload),
                timeout=60,
            )
        except Exception as e:
            print(f"[Error] HTTP request failed on index {idx}: {e}")
            continue

        if resp.status_code != 200:
            print(
                f"[Error] Claude API HTTP {resp.status_code} on index {idx}: {resp.text[:200]}"
            )
            continue

        try:
            resp_json = resp.json()
        except Exception as e:
            print(f"[Error] Failed to parse JSON response on index {idx}: {e}")
            continue

        # 官方 messages 接口返回结构：{"content": [ { "type": "text", "text": "..." }, ... ], ...}
        content_blocks = resp_json.get("content", [])
        reflection_parts: List[str] = []
        for block in content_blocks:
            if block.get("type") == "text":
                reflection_parts.append(block.get("text", ""))

        reflection = " ".join(reflection_parts).strip()
        item["reflection"] = reflection
        processed_since_last_save += 1
        print(f"[OK] index {idx} reflection: {reflection[:80]}...")

        # === checkpoint：每处理 checkpoint_every 条，就写一次盘 ===
        if processed_since_last_save >= checkpoint_every:
            try:
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                print(f"[Checkpoint] Saved intermediate results to {output_path}")
            except Exception as e:
                print(f"[Error] Failed to write checkpoint JSON: {e}")
            processed_since_last_save = 0

    # 4. 循环结束，兜底再写一次最终 JSON
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"[Done] Saved final results to {output_path}")
    except Exception as e:
        print(f"[Error] Failed to write final JSON: {e}")

if __name__ == "__main__":
    import argparse

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Generate Reflective Mode trajectories with Claude.")
    parser.add_argument("--input_json", required=True, help="Path to input annotation JSON")
    parser.add_argument("--output_json", required=True, help="Path to save output JSON with reflections")
    parser.add_argument("--image_root", default=str(PROJECT_ROOT / "M3-AD-FT"), help="Root directory of training images")
    parser.add_argument("--model", default="claude-sonnet-4-5", help="Claude model name")
    parser.add_argument("--checkpoint_every", type=int, default=10)
    parser.add_argument("--force_regen", action="store_true")
    args = parser.parse_args()

    generate_reflections_with_claude(
        json_path=args.input_json,
        output_path=args.output_json,
        image_root=args.image_root,
        model=args.model,
        checkpoint_every=args.checkpoint_every,
        force_regen=args.force_regen,
    )

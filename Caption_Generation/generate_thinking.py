"""
Step 1：先整体理解图像的物体和场景（是什么东西、处在什么大类）。

Step 2：
  - 如果 GT 是 abnormal：
      * 聚焦标注的缺陷区域；
      * 观察该区域相对整体在哪些方面“破坏了正常结构/外观/逻辑”；
      * 用细粒度缺陷的文字定义对齐这些视觉特征，确认属于哪个类型。
  - 如果 GT 是 normal：
      * 检查整体轮廓是否连续完整；
      * 检查表面纹理和颜色是否在空间上连续、自洽；
      * 检查组件数量和布局是否合理，没有明显缺失或错位；
      * 得出“结构完好、表面连续、布局合理，因此为正常”的结论。

Step 3：把上述结论压缩为 1–2 句英文：
  - abnormal：是什么物体 + 是异常的 + 缺陷类型 + 大致位置 + 一句话理由；
  - normal：是什么物体 + 结构/表面/布局完好 + 因此正常。

"""

import os
import json
import base64
from pathlib import Path
from typing import List, Dict, Any, Tuple


import requests 

# Anthropic Claude (override via ANTHROPIC_API_URL if using a custom proxy)
ANTHROPIC_API_URL = os.getenv("ANTHROPIC_API_URL", "https://api.anthropic.com/v1/messages")
ANTHROPIC_API_VERSION = "2023-06-01"


# ===== 1. system prompt =====
SYSTEM_PROMPT_FINAL = """
You are an expert vision-language inspector for industrial anomaly detection.

Your task is to look at the image and the correct anomaly information, and then write a concise final diagnosis in English, as if you personally inspected the sample.

You will be given:
- an image,(note: in abnormal samples, the image may contain one or more red bounding boxes that highlight where to inspect; the red boxes themselves are not defects, and normal samples never contain such boxes),
- the anomaly status of this sample (normal or abnormal),
- optional fine-grained defect types with their textual definitions,
- and optional defect box coordinates or a short location description (if a red bounding box is present, the actual defect—when present—lies inside the boxed region and not in the red outline itself).

Write 1–2 sentences that follow these rules:

- If the sample is abnormal:
  - briefly describe the object or scene,
  - clearly state that it is abnormal,
  - name the defect type(s),
  - and localize the defect using simple spatial terms based on the region indicated by the red box (e.g., “center”, “upper-left corner”, “along the right edge”), while remembering the red frame is not part of the defect.

- If the sample is normal:
  - briefly describe the object or scene,
  - and state that its structure, surface, and component layout appear intact and consistent, with no visible anomaly in any region, 

Important
- Do not mention bounding boxes, highlighted regions, marked areas, or any visual indicators that are not part of the physical object. Even if such information is provided for internal reasoning, your final reflection must describe the defect location only using natural spatial terms (e.g., “upper right portion”, “left edge”, “near the center”).
- Do NOT mention “labels”, “ground truth”, “JSON”, or any internal fields.
Just speak as an inspector describing what you see and your final judgment.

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
# ===== 5. 提取大类和小类 =====
def extract_object_category(image_rel: str) -> Tuple[str, str]:
    """
    根据 image 相对路径提取大类和物体类别。
    例如:
      "PCB & Electronics/short_button/test/crack/xxx.png"
    返回:
      big_class = "PCB & Electronics"
      obj_class = "short_button"
    """
    prefix = str(Path(__file__).resolve().parents[1] / "M3-AD-FT") + "/"
    image_rel = image_rel[len(prefix):] if image_rel.startswith(prefix) else image_rel # 先转化成相对路径

    if not image_rel:
        return "", ""

    # 用操作系统分隔符切分，避免空格被误切
    parts = os.path.normpath(image_rel).split(os.sep)
    big_class = parts[0] if len(parts) >= 1 else ""
    obj_class = parts[1] if len(parts) >= 2 else ""
    return big_class, obj_class



def build_user_text_final(item: Dict[str, Any]) -> str:
    """
    针对 rethink == 0 的样本：只把 GT 信息转成文字，要求模型直接给出最终诊断结论。
    不再引用 base model 的 predict。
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

    # 解析类别先验
    image_rel = item.get("image", "")
    big_class, obj_class = extract_object_category(image_rel)
    # print("当前的大类名称：" + big_class + "当前的小类名称" + obj_class)
    lines = []
    # 添加类别信息
    if big_class or obj_class:
        lines.append(f"Object category: {obj_class or 'unknown'} (group: {big_class or 'unknown'}).")

    # 添加逻辑异常描述
    if big_class == "Logical & Relational Scenes": 
        description = ""
        if obj_class == "breakfast_box":
            description = "The breakfast box is divided into two compartments. The left compartment is used exclusively for fruit and contains exactly two mandarins and one nectarine. The right compartment is filled to capacity and contains granola, as well as a mixture of banana chips and nuts. Within the right compartment, the granola occupies the upper portion and accounts for a larger share of the space (approximately three-fifths), while the banana chips and nuts are mixed together in the lower portion."
            # print("当前的obj类别对应的description：" + description)
        elif obj_class == "splicing_connectors":
            description = "Two connectors must be linked using a yellow wire; three connectors must be linked using a blue wire; and five connectors must be linked using an orange wire. The numbers of connectors on the left and right sides must be identical. The wire should be attached to corresponding positions on the two connectors. Exactly two connectors are required, and there must be one and only one wire connecting the two connectors. The wire length must not be excessively short."
            # print("当前的obj类别对应的description：" + description)
        # print("当前的obj类别对应的description：" + description)
        lines.append(f"Normal sence description: {description or 'unknown'}.")
    
    lines.append(f"Anomaly status: {'abnormal' if has_anomaly else 'normal'}.")

    if has_anomaly and types:
        lines.append("Fine-grained defect types and definitions:")
        seen = set()
        for t in types:
            if t in seen:
                continue
            seen.add(t)
            definition = DEFECT_DEFINITIONS.get(
                t, "No detailed definition is provided for this defect type."
            )
            lines.append(f"- type: {t}")
            lines.append(f"  definition: {definition}")
    else:
        lines.append("This is a normal sample with no defect types.")

    if has_anomaly and bboxes:
        lines.append("Defect boxes (image coordinates, for your internal reasoning only):")
        for b in bboxes:
            lines.append(f"- {b}")
    else:
        lines.append("No defect boxes are provided.")

    user_text = "\n".join(lines) + """

        Now write a 1–2 sentence final diagnosis as instructed in the system prompt.
        Do not mention labels, ground truth, or JSON; just describe the image and its (normal or abnormal) status with a brief explanation.
        """
    return user_text

def generate_thinks_with_claude(
    json_path: str,
    output_path: str,
    image_root: str,
    model: str = "claude-sonnet-4-5",
    checkpoint_every: int = 10,
    force_regen: bool = False,
) -> None:
    """
    针对 'rethink == 0' 的样本，直接生成最终诊断结论（1-2句），
    写入字段 item["final_caption"]（你可以按需改名）。

    json_path: 输入 JSON 文件路径
    output_path: 带有 final_caption 字段的新 JSON 输出路径
    image_root: 图像根目录
    model: Claude 模型名称
    checkpoint_every: 每处理多少条就 checkpoint 一次
    force_regen: 是否强制覆盖已有的 final_caption
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("Please set ANTHROPIC_API_KEY in your environment first.")

    headers = {
        "x-api-key": api_key,
        "anthropic-version": ANTHROPIC_API_VERSION,
        "content-type": "application/json",
    }

    with open(json_path, "r", encoding="utf-8") as f:
        data: List[Dict[str, Any]] = json.load(f)

    processed_since_last_save = 0
    # total_think = sum(int(item.get("rethink", 0)) == 0 for item in data)
    # print(f"Total samples with rethink == 0: {total_think}")

    for idx, item in enumerate(data):
        # # 只处理不需要反思的样本（rethink == 0）
        # if int(item.get("rethink", 0)) != 0:
        #     continue

        # 如果已经有 final_caption，并且不强制重算，就跳过
        if not force_regen and item.get("final_caption"):
            # print(f"[Skip] index {idx} already has final_caption.")
            continue

        image_rel = item.get("image", "")
        image_path = os.path.join(image_root, image_rel)

        if not os.path.exists(image_path):
            print(f"[Warning] image not found: {image_path}, skip this sample.")
            continue

        try:
            image_b64 = load_image_base64(image_path)
        except Exception as e:
            print(f"[Error] failed to load image {image_path}: {e}")
            continue

        media_type = guess_media_type(image_path)
        user_text = build_user_text_final(item)

        payload = {
            "model": model,
            "max_tokens": 128,  # 1-2句足够，用128即可
            "temperature": 0.2,
            "system": SYSTEM_PROMPT_FINAL,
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
                timeout=120,  # 最终诊断一般也不长，但给稍长一点超时时间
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

        content_blocks = resp_json.get("content", [])
        text_parts: List[str] = []
        for block in content_blocks:
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))

        final_caption = " ".join(text_parts).strip()
        item["final_caption"] = final_caption
        processed_since_last_save += 1
        print(f"[OK] index {idx} final_caption: {final_caption[:80]}...")

        if processed_since_last_save >= checkpoint_every:
            try:
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                print(f"[Checkpoint] Saved intermediate results to {output_path}")
            except Exception as e:
                print(f"[Error] Failed to write checkpoint JSON: {e}")
            processed_since_last_save = 0

    # 结束时兜底保存
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"[Done] Saved final results with final_caption to {output_path}")
    except Exception as e:
        print(f"[Error] Failed to write final JSON: {e}")


if __name__ == "__main__":
    import argparse

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Generate Thinking Mode trajectories with Claude.")
    parser.add_argument("--input_json", required=True, help="Path to input annotation JSON")
    parser.add_argument("--output_json", required=True, help="Path to save output JSON with thinking captions")
    parser.add_argument("--image_root", default=str(PROJECT_ROOT / "M3-AD-FT"), help="Root directory of training images")
    parser.add_argument("--model", default="claude-sonnet-4-5", help="Claude model name")
    parser.add_argument("--checkpoint_every", type=int, default=10)
    parser.add_argument("--force_regen", action="store_true")
    args = parser.parse_args()

    generate_thinks_with_claude(
        json_path=args.input_json,
        output_path=args.output_json,
        image_root=args.image_root,
        model=args.model,
        checkpoint_every=args.checkpoint_every,
        force_regen=args.force_regen,
    )


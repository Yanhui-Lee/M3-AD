"""
从 Json + predict中解析机构化结果用于计算metric
"""

# tools/parsers.py

"""
从 Json + predict中解析结构化结果用于计算 metric
只负责：从 <answer>/<type>/<location> 以及 GT 字段中抽取信息，并把 location 统一为
    boxes = [(x1, y1, x2, y2), ...]   (全部为归一化坐标 [0,1])

# tools/parsers.py
"""

import json
import re
from typing import List, Optional, Tuple, Dict, Any
from pathlib import Path
import sys
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
    
from tools.schemas import Sample, ParsedPred, Box


# -----------------------------
# Tag extraction from <answer>/<type>/<location>
# -----------------------------
_TAG_RE: Dict[str, re.Pattern] = {
    "answer": re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL | re.IGNORECASE),
    "type": re.compile(r"<type>(.*?)</type>", flags=re.DOTALL | re.IGNORECASE),
    "location": re.compile(r"<location>(.*?)</location>", flags=re.DOTALL | re.IGNORECASE),
}


def extract_tag(text: str, tag: str) -> Optional[str]:
    """
    Extract the inner content of an XML-like tag in the model output.
    Return None if not found.
    """
    if not isinstance(text, str):
        return None
    pat = _TAG_RE.get(tag)
    if pat is None:
        return None
    m = pat.search(text)
    if not m:
        return None
    return m.group(1).strip()


def normalize_yesno(x: Optional[str]) -> Optional[str]:
    """
    Normalize answer to {"yes","no"} or None.
    """
    if x is None:
        return None
    x = x.strip().lower()
    if x in ("yes", "no"):
        return x
    return None


# -----------------------------
# Type parsing
# -----------------------------
def parse_type_list(s: Optional[str]) -> List[str]:
    """
    Parse anomaly types string into a list of phrases.

    Supported separators:
      - Explicit symbols: ; , | /
      - Chinese separators: ； ， 、
      - Line breaks / tabs: \n \r \t

    NOTE:
      - Do NOT split on normal spaces, because anomaly types can be phrases
        (e.g., "missing component", "foreign object intrusion").
    """
    if not s or not isinstance(s, str):
        return []

    # normalize Chinese separators to English comma
    s = s.replace("；", ",").replace("，", ",").replace("、", ",")

    # split by explicit separators OR line breaks / tabs (NOT normal spaces)
    parts = re.split(r"[;,|/]+|[\r\n\t]+", s)

    # strip whitespace around each part
    parts = [p.strip() for p in parts if p.strip()]

    # drop none-like tokens
    drop = {
        "none", "null", "no", "no defect", "no defects", "normal"
    }
    parts = [p for p in parts if p.lower() not in drop]

    return parts


# -----------------------------
# Location parsing (ALL normalized)
# pred: could be "0.1,0.2,0.3,0.4" / "0.1, 0.2, 0.3, 0.4" / "[...]" / "(...)"
# gt: "(x1,y1) (x2,y2)" per line, multiple lines -> multiple boxes
# Output: List[(x1,y1,x2,y2)]
# -----------------------------
_NUM_RE = re.compile(r"[0-9]*\.?[0-9]+")


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def sanitize_box(b: Tuple[float, float, float, float]) -> Box:
    """
    Clamp to [0,1], and reorder coordinates to ensure x1<=x2, y1<=y2.
    """
    x1, y1, x2, y2 = map(float, b)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (clamp01(x1), clamp01(y1), clamp01(x2), clamp01(y2))


def parse_boxes_from_text(loc_text: Optional[str]) -> List[Box]:
    """
    Parse a normalized location string into a list of boxes.

    Strategy:
      - Extract all numbers from loc_text
      - Group them by 4: (x1,y1,x2,y2) -> one box
      - Clamp to [0,1] and reorder if needed

    Supported:
      - "(x1,y1) (x2,y2)" (GT format, one box per line; multiple lines -> multiple boxes)
      - "[x1, y1, x2, y2]"
      - "(x1, y1, x2, y2)"
      - "x1,y1,x2,y2"
      - separators could be commas/spaces, with optional brackets
    """
    if not loc_text or not isinstance(loc_text, str):
        return []

    nums = _NUM_RE.findall(loc_text)
    if len(nums) < 4:
        return []

    vals = list(map(float, nums))

    boxes: List[Box] = []
    for i in range(0, len(vals) - 3, 4):
        x1, y1, x2, y2 = vals[i:i + 4]
        boxes.append(sanitize_box((x1, y1, x2, y2)))

    return boxes


# -----------------------------
# Record -> Sample
# -----------------------------
def parse_record(rec: Dict[str, Any]) -> Sample:
    """
    Convert one JSON record to a Sample.

    Expected keys (your current JSON):
      - rel_image
      - image
      - predict
      - answer (GT "yes"/"no")
      - type (GT type string, may be empty)
      - location (GT location string, may be empty)
    """
    image_path = rec.get("image", "") or ""
    pred_raw = rec.get("predict", "") or ""

    # Pred tags
    pred_answer = normalize_yesno(extract_tag(pred_raw, "answer"))
    pred_type_raw = extract_tag(pred_raw, "type")
    pred_loc_raw = extract_tag(pred_raw, "location")

    pred = ParsedPred(
        answer=pred_answer,
        types=parse_type_list(pred_type_raw),
        boxes=parse_boxes_from_text(pred_loc_raw),
    )

    # GT fields
    gt_answer = (rec.get("answer") or "").strip().lower()
    gt_types = parse_type_list(rec.get("type", ""))
    gt_boxes = parse_boxes_from_text(rec.get("location", ""))

    return Sample(
        rel_image=rec.get("rel_image", "") or "",
        image_path=image_path,
        gt_answer=gt_answer,
        gt_types=gt_types,
        gt_boxes=gt_boxes,
        pred_raw=pred_raw,
        pred=pred,
    )


def load_json_records(json_path: str) -> List[Dict[str, Any]]:
    """
    Load JSON records from file.
    Supports:
      - root is a list: [ {...}, {...} ]
      - root is a dict with common list keys: {"data":[...]} etc.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        # common wrappers
        for k in ("data", "results", "predictions", "items"):
            if k in data and isinstance(data[k], list):
                return data[k]
        # otherwise: maybe dict values are records
        vals = list(data.values())
        if vals and all(isinstance(v, dict) for v in vals):
            return vals

    raise ValueError("Unsupported JSON format: root must be a list or dict containing a list.")


def load_samples(json_path: str) -> List[Sample]:
    """
    Load samples from your prediction JSON file.
    """
    records = load_json_records(json_path)
    samples: List[Sample] = []
    for r in records:
        if not isinstance(r, dict):
            continue
        samples.append(parse_record(r))
    return samples

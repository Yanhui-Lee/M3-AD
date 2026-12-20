"""
dataclass 定义： Sample / ParsePred
"""

# tools/schemas.py
from dataclasses import dataclass
from typing import List, Optional, Tuple

# Normalized box in [0,1]
Box = Tuple[float, float, float, float]  # (x1, y1, x2, y2)


@dataclass
class ParsedPred:
    """
    Parsed prediction from the model output string.
    """
    answer: Optional[str]          # "yes"/"no"/None
    types: List[str]               # predicted anomaly type phrases (may be empty)
    boxes: List[Box]               # predicted boxes (normalized) (may be empty)


@dataclass
class Sample:
    """
    A single evaluation sample: GT + parsed prediction.
    """
    rel_image: str
    image_path: str
    gt_answer: str                 # "yes"/"no"
    gt_types: List[str]            # parsed from record["type"]
    gt_boxes: List[Box]            # parsed from record["location"]
    pred_raw: str                  # original model output text
    pred: ParsedPred               # parsed model output
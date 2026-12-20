"""
accuracy / hard-F1等指标函数
"""

# tools/metrics.py
# tools/metric_calculators.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import re
from difflib import SequenceMatcher

Box = Tuple[float, float, float, float]  # (x1,y1,x2,y2) normalized to [0,1]


# -----------------------------
# Localization: Hard Micro-F1@IoU (1-to-1 matching)
# -----------------------------
class LocationMetricCalculator:
    def __init__(self, iou_thr: float = 0.3):
        self.iou_thr = float(iou_thr)

    def _sanitize_box(self, b: Box) -> Box:
        x1, y1, x2, y2 = b
        x1 = min(1.0, max(0.0, float(x1)))
        y1 = min(1.0, max(0.0, float(y1)))
        x2 = min(1.0, max(0.0, float(x2)))
        y2 = min(1.0, max(0.0, float(y2)))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        return (x1, y1, x2, y2)

    def iou(self, box1: Box, box2: Box) -> float:
        x1, y1, x2, y2 = self._sanitize_box(box1)
        X1, Y1, X2, Y2 = self._sanitize_box(box2)

        inter_w = max(0.0, min(x2, X2) - max(x1, X1))
        inter_h = max(0.0, min(y2, Y2) - max(y1, Y1))
        inter = inter_w * inter_h

        a1 = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        a2 = max(0.0, X2 - X1) * max(0.0, Y2 - Y1)
        union = a1 + a2 - inter
        return inter / union if union > 0.0 else 0.0

    def match_1to1_counts(self, pred_boxes: List[Box], gt_boxes: List[Box]) -> Tuple[int, int, int]:
        """
        Hard matching:
          - candidate if IoU >= iou_thr
          - greedy 1-to-1 by IoU desc
        Returns: (tp, fp, fn)
        """
        pr = [self._sanitize_box(b) for b in (pred_boxes or [])]
        gt = [self._sanitize_box(b) for b in (gt_boxes or [])]

        pairs: List[Tuple[float, int, int]] = []
        for pi, pb in enumerate(pr):
            for gi, gb in enumerate(gt):
                v = self.iou(pb, gb)
                if v >= self.iou_thr:
                    pairs.append((v, pi, gi))

        pairs.sort(key=lambda x: x[0], reverse=True)

        used_p = set()
        used_g = set()
        tp = 0
        for v, pi, gi in pairs:
            if pi in used_p or gi in used_g:
                continue
            used_p.add(pi)
            used_g.add(gi)
            tp += 1

        fp = len(pr) - len(used_p)
        fn = len(gt) - len(used_g)
        return tp, fp, fn

    def hard_micro_f1(self, pred_boxes: List[Box], gt_boxes: List[Box]) -> float:
        tp, fp, fn = self.match_1to1_counts(pred_boxes, gt_boxes)
        denom = 2 * tp + fp + fn
        return (2 * tp / denom) if denom > 0 else 0.0


# -----------------------------
# Type: Hard Micro-F1 (set-level, optional taxonomy mapping)
# -----------------------------


class TypeMetricCalculator:
    """
    Type Hard Micro-F1 based on your predefined similarity (reward) rules.

    A predicted type token p and a GT type token g are considered a HARD match iff:
        similarity(p, g) >= tau
    where similarity is computed by your rules:
        exact_match     -> 1.0
        semantic_match  -> 0.85
        category_match  -> >= 0.6  (interpolated by confidence)
        fuzzy_match     -> <= 0.4  (NOT accepted as hard match)
        group_match     -> 0.3     (NOT accepted as hard match)
        no_match        -> 0.0

    Therefore, setting tau=0.6 ensures ONLY:
        exact, semantic, category
    can be counted as TP.

    Additional requirements:
      - normalize text (underscore->space etc.)
      - deduplicate (set-level semantics)
      - greedy 1-to-1 matching by similarity desc
      - return (tp, fp, fn) so outer code can compute GLOBAL micro-F1
    """

    def __init__(self, tau: float = 0.6, fuzzy_threshold: float = 0.7):
        self.tau = float(tau)
        self.fuzzy_threshold = float(fuzzy_threshold)

        # ---- taxonomy (same as before) ----
        self.anomaly_vocabulary = {
            "Foreign Material": [
                "foreign material", "debris", "contamination",
                "foreign object intrusion", "foreign object", "intrusion",
            ],
            "Irregular Surface": [
                "irregular surface", "discontinuity", "indentation", "deviation",
                "pitting", "dent", "irregularity", "roughness", "protrusion",
            ],
            "Material Anomaly": [
                "material anomaly", "corrosion", "moisture",
                "oxidation corrosion", "oxidation", "rusty", "rust",
            ],
            "Surface Damage": [
                "surface damage", "tear", "scratch", "abrasion", "scrape", "scuff",
            ],
            "Deformation": [
                "deformation", "bent", "warping", "distortion",
            ],
            "Damage": [
                "damage", "broken", "breakage", "crack", "gap",
                "fracture", "fragmentation", "hole",
            ],
            "Separation": [
                "separation", "peeling", "delamination",
            ],
            "Position Errors": [
                "position errors", "position error", "component misalignment",
                "misalignment", "displacement",
            ],
            "Completeness Errors": [
                "completeness errors", "completeness error",
                "component missing", "missing component",
                "quantity errors", "quantity error",
            ],
            "Configuration Errors": [
                "configuration errors", "configuration error",
                "wrong combination", "layout error", "assembly error",
            ],
            "Specification Errors": [
                "specification errors", "specification error",
                "size errors", "size error", "color error",
            ],
        }

        # group mapping (same as your reward rules)
        self.category_mapping = {
            "Surface Anomaly": [
                "Foreign Material",
                "Irregular Surface",
                "Material Anomaly",
                "Surface Damage",
            ],
            "Structural Anomaly": [
                "Deformation",
                "Damage",
                "Separation",
            ],
            "Logical Anomaly": [
                "Position Errors",
                "Completeness Errors",
                "Configuration Errors",
                "Specification Errors",
            ],
        }

        self.group_vocabulary = {
            "Surface Anomaly": [
                "surface anomaly",
                "surface anomalies",
                "surface abnormality",
                "surface defect",
                "surface defects",
            ],
            "Structural Anomaly": [
                "structural anomaly",
                "structural anomalies",
                "structural abnormality",
                "structural defect",
                "structural defects",
            ],
            "Logical Anomaly": [
                "logical anomaly",
                "logical anomalies",
                "logical error",
                "logical errors",
                "assembly anomaly",
                "assembly anomalies",
            ],
        }

        # keep the same score table, but metric only uses threshold tau
        self.score_exact = 1.0
        self.score_semantic = 0.85
        self.score_category = 0.6
        self.score_fuzzy_scale = 0.4
        self.score_group = 0.3
        self.score_none = 0.0

        self._build_lookup_index()

    # -------------------------
    # normalization + indices
    # -------------------------
    def _normalize_text(self, text: str) -> str:
        if not text:
            return ""
        text = text.lower().strip()
        text = text.replace("_", " ")
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s-]", "", text)
        return text

    def _build_lookup_index(self):
        # keyword -> category
        self.keyword_to_category: Dict[str, str] = {}
        for category, keywords in self.anomaly_vocabulary.items():
            self.keyword_to_category[self._normalize_text(category)] = category
            for kw in keywords:
                self.keyword_to_category[self._normalize_text(kw)] = category

        # category -> group
        self.category_to_group: Dict[str, str] = {}
        for group, cats in self.category_mapping.items():
            for c in cats:
                self.category_to_group[c] = group

        # group keyword -> group
        self.group_keyword_to_group: Dict[str, str] = {}
        for group, terms in self.group_vocabulary.items():
            self.group_keyword_to_group[self._normalize_text(group)] = group
            for t in terms:
                self.group_keyword_to_group[self._normalize_text(t)] = group

    # -------------------------
    # similarity rules (copied from your reward logic)
    # -------------------------
    def _get_group_from_text(self, text: str) -> Optional[str]:
        if not text:
            return None
        return self.group_keyword_to_group.get(self._normalize_text(text))

    def _find_best_match_category(self, text: str) -> Tuple[Optional[str], float]:
        """
        Return (category, confidence) using exact/containment/fuzzy over keyword_to_category.
        This mirrors your AnomalyRewardCalculator._find_best_match() behavior.
        """
        norm = self._normalize_text(text)
        if not norm:
            return None, 0.0

        # exact keyword hit
        if norm in self.keyword_to_category:
            return self.keyword_to_category[norm], 1.0

        # semantic containment -> early return best
        best_cat = None
        best_conf = 0.0
        for kw_norm, cat in self.keyword_to_category.items():
            if norm in kw_norm or kw_norm in norm:
                shorter = min(len(norm), len(kw_norm))
                longer = max(len(norm), len(kw_norm))
                conf = (shorter / longer) if longer > 0 else 0.0
                if conf > best_conf:
                    best_conf = conf
                    best_cat = cat
        if best_cat:
            return best_cat, best_conf

        # fuzzy
        for kw_norm, cat in self.keyword_to_category.items():
            sim = SequenceMatcher(None, norm, kw_norm).ratio()
            if sim >= self.fuzzy_threshold and sim > best_conf:
                best_conf = sim
                best_cat = cat

        return best_cat, best_conf

    def similarity(self, predicted: str, actual: str) -> float:
        """
        Compute similarity using your predefined reward rules.
        (We call it similarity here; it's the same rule set.)
        """
        if not predicted or not actual:
            return self.score_none

        pred_norm = self._normalize_text(predicted)
        act_norm = self._normalize_text(actual)

        pred_group_from_text = self._get_group_from_text(predicted)
        act_group_from_text = self._get_group_from_text(actual)

        pred_cat, pred_conf = self._find_best_match_category(predicted)
        act_cat, act_conf = self._find_best_match_category(actual)

        pred_group_from_cat = self.category_to_group.get(pred_cat) if pred_cat else None
        act_group_from_cat = self.category_to_group.get(act_cat) if act_cat else None

        final_pred_group = pred_group_from_text or pred_group_from_cat
        final_act_group = act_group_from_text or act_group_from_cat

        # different groups -> no match
        if final_pred_group and final_act_group and final_pred_group != final_act_group:
            return self.score_none

        # group-text shortcut
        if pred_group_from_text and (not act_group_from_text) and final_act_group == pred_group_from_text:
            return self.score_group
        if act_group_from_text and (not pred_group_from_text) and final_pred_group == act_group_from_text:
            return self.score_group

        # 1) exact
        if pred_norm == act_norm:
            return self.score_exact

        # 2) semantic containment
        if pred_norm in act_norm or act_norm in pred_norm:
            return self.score_semantic

        # 3) if cannot map to categories, allow fuzzy (scaled)
        if (pred_cat is None) or (act_cat is None):
            sim = SequenceMatcher(None, pred_norm, act_norm).ratio()
            if sim >= self.fuzzy_threshold:
                return sim * self.score_fuzzy_scale
            return self.score_none

        # 4) same category -> interpolate [0.6, 0.85]
        if pred_cat == act_cat:
            base = self.score_category
            conf_factor = min(pred_conf, act_conf)
            return base + (self.score_semantic - base) * conf_factor

        # 5) same group -> group match
        if pred_group_from_cat and act_group_from_cat and pred_group_from_cat == act_group_from_cat:
            return self.score_group

        # 6) fuzzy (scaled)
        sim = SequenceMatcher(None, pred_norm, act_norm).ratio()
        if sim >= self.fuzzy_threshold:
            return sim * self.score_fuzzy_scale

        return self.score_none

    # -------------------------
    # dedup + 1-to-1 hard matching
    # -------------------------
    def _dedup(self, types: List[str]) -> List[str]:
        """
        Normalize + deduplicate, keep deterministic order.
        We keep normalized tokens for matching.
        """
        out: List[str] = []
        seen = set()
        for t in types or []:
            if not isinstance(t, str):
                continue
            n = self._normalize_text(t)
            if not n or n in seen:
                continue
            seen.add(n)
            out.append(n)
        return out

    def match_1to1_counts(self, pred_types: List[str], gt_types: List[str]) -> Tuple[int, int, int]:
        """
        Hard matching based on similarity threshold tau + greedy 1-to-1 by similarity desc.
        Returns: (tp, fp, fn)
        """
        pr = self._dedup(pred_types)
        gt = self._dedup(gt_types)

        pairs: List[Tuple[float, int, int]] = []
        for pi, p in enumerate(pr):
            for gi, g in enumerate(gt):
                s = float(self.similarity(p, g))
                if s >= self.tau:  # ONLY exact/semantic/category can pass when tau=0.6
                    pairs.append((s, pi, gi))

        pairs.sort(key=lambda x: x[0], reverse=True)

        used_p = set()
        used_g = set()
        tp = 0
        for s, pi, gi in pairs:
            if pi in used_p or gi in used_g:
                continue
            used_p.add(pi)
            used_g.add(gi)
            tp += 1

        fp = len(pr) - len(used_p)
        fn = len(gt) - len(used_g)
        return tp, fp, fn

    # -------------------------
    # public API (same as before)
    # -------------------------
    def hard_counts(self, pred_types: List[str], gt_types: List[str]) -> Tuple[int, int, int]:
        return self.match_1to1_counts(pred_types, gt_types)

    def hard_micro_f1(self, pred_types: List[str], gt_types: List[str]) -> float:
        tp, fp, fn = self.match_1to1_counts(pred_types, gt_types)
        denom = 2 * tp + fp + fn
        return (2 * tp / denom) if denom > 0 else 0.0



# -----------------------------
# Overall metrics (Accuracy + Balanced Accuracy + Type/Loc micro-F1)
# -----------------------------
@dataclass
class MetricResult:
    answer_acc: float
    answer_bal_acc: float
    type_hard_micro_f1: float
    loc_hard_micro_f1: float
    iou_thr: float
    num_samples: int
    num_anomaly: int


def compute_metrics(
    samples: List,
    iou_thr: float = 0.3,
    tau: float = 0.6,
    fuzzy_threshold: float = 0.7,
) -> MetricResult:
    """
    samples: List[Sample] from parsers.py
    """
    loc_calc = LocationMetricCalculator(iou_thr=iou_thr)
    type_calc = TypeMetricCalculator(tau = tau, fuzzy_threshold = fuzzy_threshold)

    # ---- answer acc + balanced acc ----
    total = 0
    correct = 0
    yes_total = yes_correct = 0
    no_total = no_correct = 0

    # ---- type/loc counts on anomaly images ----
    TP_t = FP_t = FN_t = 0
    TP_l = FP_l = FN_l = 0
    num_anomaly = 0

    for s in samples:
        gt_ans = (s.gt_answer or "").strip().lower()
        pr_ans = (s.pred.answer or "").strip().lower() if s.pred.answer else None

        if gt_ans in ("yes", "no"):
            total += 1
            correct += int(pr_ans == gt_ans)
            if gt_ans == "yes":
                yes_total += 1
                yes_correct += int(pr_ans == "yes")
            else:
                no_total += 1
                no_correct += int(pr_ans == "no")

        # only anomaly images for type/location metrics
        if gt_ans != "yes":
            continue
        num_anomaly += 1

        # gate: if not predicted as anomaly, ignore types/boxes
        if pr_ans != "yes":
            pred_types = []
            pred_boxes = []
        else:
            pred_types = s.pred.types
            pred_boxes = s.pred.boxes

        gt_types = s.gt_types
        gt_boxes = s.gt_boxes

        tp, fp, fn = type_calc.hard_counts(pred_types, gt_types)
        TP_t += tp; FP_t += fp; FN_t += fn

        tp, fp, fn = loc_calc.match_1to1_counts(pred_boxes, gt_boxes)
        TP_l += tp; FP_l += fp; FN_l += fn

    answer_acc = (correct / total) if total else 0.0
    recall_yes = (yes_correct / yes_total) if yes_total else 0.0
    recall_no = (no_correct / no_total) if no_total else 0.0
    answer_bal_acc = 0.5 * (recall_yes + recall_no)

    denom_t = 2 * TP_t + FP_t + FN_t
    type_f1 = (2 * TP_t / denom_t) if denom_t > 0 else 0.0

    denom_l = 2 * TP_l + FP_l + FN_l
    loc_f1 = (2 * TP_l / denom_l) if denom_l > 0 else 0.0

    return MetricResult(
        answer_acc=answer_acc,
        answer_bal_acc=answer_bal_acc,
        type_hard_micro_f1=type_f1,
        loc_hard_micro_f1=loc_f1,
        iou_thr=float(iou_thr),
        num_samples=len(samples),
        num_anomaly=num_anomaly,
    )

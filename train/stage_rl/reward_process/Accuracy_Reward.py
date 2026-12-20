from typing import List, Tuple
import re
from difflib import SequenceMatcher

class LocationRewardCalculator:
    # Location Reward

    """
    需要将bbox进行转化，转化成可以处理的形式，如下
    boxes = [
        (0.12, 0.18, 0.34, 0.42),
        (0.55, 0.60, 0.78, 0.82),
    ]
    """
    Box = Tuple[float, float, float, float]  # (x1, y1, x2, y2) normalized to [0,1]
    def parse_location_points(self, text: str) -> List[Box]:
        """
        Parse location string of the form:
            (x1,y1) (x2,y2)
            (x1,y1) (x2,y2)
        into:
            [(x1, y1, x2, y2), ...]
        """

        # 匹配一行中的两个点：(x1,y1) (x2,y2)
        pattern = re.compile(
            r'\(\s*([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)\s*\)\s*'
            r'\(\s*([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)\s*\)'
        )

        boxes: List[LocationRewardCalculator.Box] = []

        for line in text.strip().splitlines():
            m = pattern.search(line)
            if not m:
                continue  # 忽略不合法行（对 LLM 输出很重要）

            x1, y1, x2, y2 = map(float, m.groups())
            boxes.append((x1, y1, x2, y2))

        return boxes

    def _sanitize_box(self, b: Box) -> Box:
        """Clamp to [0,1] and ensure (x1<=x2, y1<=y2)."""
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


    def _iou_norm(self, box1: Box, box2: Box) -> float:
        """IoU for normalized continuous boxes."""
        x1, y1, x2, y2 = self._sanitize_box(box1)
        X1, Y1, X2, Y2 = self._sanitize_box(box2)

        inter_w = max(0.0, min(x2, X2) - max(x1, X1))
        inter_h = max(0.0, min(y2, Y2) - max(y1, Y1))
        inter = inter_w * inter_h

        a1 = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        a2 = max(0.0, X2 - X1) * max(0.0, Y2 - Y1)
        union = a1 + a2 - inter
        if union <= 0.0:
            return 0.0
        return inter / union


    def soft_micro_f1_at_iou(
        self, 
        pred_boxes: List[Box],
        gt_boxes: List[Box],
        iou_thr: float = 0.3,
    ) -> float:
        """
        Soft Micro-F1@IoU for localization reward.

        - One-to-one greedy matching by descending IoU.
        - IoU threshold is used ONLY to filter reasonable matching candidates.
        - TP is accumulated as continuous IoU values.
        - FP / FN are counted structurally.

        Returns:
            Soft-F1 score in [0, 1].
        """
        # sanitize boxes
        gt = [self._sanitize_box(b) for b in gt_boxes]
        pr = [self._sanitize_box(b) for b in pred_boxes]

        # build candidate pairs with IoU >= threshold
        pairs = []
        for pi, pb in enumerate(pr):
            for gi, gb in enumerate(gt):
                v = self._iou_norm(pb, gb)
                if v >= iou_thr:
                    pairs.append((v, pi, gi))

        # greedy 1-to-1 matching (max IoU first)
        pairs.sort(reverse=True, key=lambda x: x[0])
        used_p = set()
        used_g = set()
        soft_tp = 0.0

        for v, pi, gi in pairs:
            if pi in used_p or gi in used_g:
                continue
            used_p.add(pi)
            used_g.add(gi)
            soft_tp += v  # 🔑 continuous TP contribution

        # structural errors
        fp = len(pr) - len(used_p)
        fn = len(gt) - len(used_g)

        denom = 2.0 * soft_tp + fp + fn
        if denom <= 0.0:
            return 0.0

        return 2.0 * soft_tp / denom
    
    def get_location_reward(self, pre_location:str, gt_location:str) -> float:
        location_reward = 0.0
        pre_boxes = self.parse_location_points(pre_location)
        gt_boxes = self.parse_location_points(gt_location)
        location_reward = self.soft_micro_f1_at_iou(pre_boxes, gt_boxes)
        return location_reward

class AnomalyRewardCalculator:
    # 1-1的异常类型奖励计算
    def __init__(self):

        self.anomaly_vocabulary = {
            # ---------------- Surface Anomaly ----------------
            "Foreign Material": [
                "foreign material",
                "debris",
                "contamination",
                "foreign object intrusion",
                "foreign object",
                "intrusion",
            ],
            "Irregular Surface": [
                "irregular surface",
                "discontinuity",
                "indentation",
                "deviation",
                "pitting",
                "dent",
                "irregularity",
                "roughness",
                "protrusion",
            ],
            "Material Anomaly": [
                "material anomaly",
                "corrosion",
                "moisture",
                "oxidation corrosion",
                "oxidation",
                "rusty",
                "rust",
            ],
            "Surface Damage": [
                "surface damage",
                "tear",
                "scratch",
                "abrasion",
                "scrape",
                "scuff",
            ],

            # ---------------- Structural Anomaly ----------------
            "Deformation": [
                "deformation",
                "bent",
                "warping",
                "distortion",
            ],
            "Damage": [
                "damage",
                "broken",
                "breakage",
                "crack",
                "gap",
                "fracture",
                "fragmentation",
                "hole",
            ],
            "Separation": [
                "separation",
                "peeling",
                "delamination",
            ],

            # ---------------- Logical Anomaly ----------------
            "Position Errors": [
                "position errors",
                "position error",
                "component misalignment",
                "misalignment",
                "displacement",
            ],
            "Completeness Errors": [
                "completeness errors",
                "completeness error",
                "component missing",
                "missing component",
                "quantity errors",
                "quantity error",
            ],
            "Configuration Errors": [
                "configuration errors",
                "configuration error",
                "wrong combination",
                "layout error",
                "assembly error",
            ],
            "Specification Errors": [
                "specification errors",
                "specification error",
                "size errors",
                "size error",
                "color error",
            ],
        }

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



        self.reward_config = {
            'exact_match': 1.0,      # exact match
            'semantic_match': 0.85,  # semantic match
            'category_match': 0.6,   # category match
            'fuzzy_match': 0.4,      # fuzzy match
            'group_match': 0.3,      # group match
            'no_match': 0.0          # else
        }
        
        # fuzzy matching threshold
        self.fuzzy_threshold = 0.7
        
        self._build_lookup_index()
    
    def _build_lookup_index(self):
        self.keyword_to_category = {}
        self.category_to_group = {}
        

        for category, keywords in self.anomaly_vocabulary.items():

            self.keyword_to_category[self._normalize_text(category)] = category
            
            for keyword in keywords:
                self.keyword_to_category[self._normalize_text(keyword)] = category
        

        for group, categories in self.category_mapping.items():
            for category in categories:
                self.category_to_group[category] = group
        

        self.group_keyword_to_group = {}
        for group, terms in self.group_vocabulary.items():
            self.group_keyword_to_group[self._normalize_text(group)] = group

            for t in terms:
                self.group_keyword_to_group[self._normalize_text(t)] = group
    
    def _normalize_text(self, text: str) -> str:
        if not text:
            return ""

        # 1) lowercase + strip
        text = text.lower().strip()

        # 2) underscore -> space  ⭐ 新增（关键）
        text = text.replace("_", " ")

        # 3) collapse all whitespace to single space
        text = re.sub(r"\s+", " ", text)

        # 4) remove punctuation except word chars, space, hyphen
        text = re.sub(r"[^\w\s-]", "", text)

        return text

    
    def _find_best_match(self, text: str) -> tuple:

        normalized_text = self._normalize_text(text)
        
        # exact match
        if normalized_text in self.keyword_to_category:
            return self.keyword_to_category[normalized_text], 1.0
        
        # semantic match
        best_category = None
        best_confidence = 0.0
        
        for keyword, category in self.keyword_to_category.items():
            if normalized_text in keyword or keyword in normalized_text:
                shorter = min(len(normalized_text), len(keyword))
                longer = max(len(normalized_text), len(keyword))
                confidence = shorter / longer
                
                if confidence > best_confidence:
                    best_confidence = confidence
                    best_category = category
        
        if best_category:
            return best_category, best_confidence
        
        # fuzzy match
        for keyword, category in self.keyword_to_category.items():
            similarity = SequenceMatcher(None, normalized_text, keyword).ratio()
            if similarity >= self.fuzzy_threshold and similarity > best_confidence:
                best_confidence = similarity
                best_category = category
        
        return best_category, best_confidence
    
    def _get_group_from_text(self, text: str):

        if not text:
            return None
        norm = self._normalize_text(text)
        return self.group_keyword_to_group.get(norm)

    
    def compute_reward(self, predicted: str, actual: str) -> float:
        """
        calculate type reward
        
        Args:
            predicted: gpt predict type
            actual: gt type
            
        Returns:
            reward (0.0 - 1.0)
        """
        if not predicted or not actual:
            return self.reward_config['no_match']


        # normalize
        pred_norm = self._normalize_text(predicted)
        actual_norm = self._normalize_text(actual)
        
        pred_group_from_text = self._get_group_from_text(predicted)
        actual_group_from_text = self._get_group_from_text(actual)

        pred_category, pred_conf = self._find_best_match(predicted)
        actual_category, actual_conf = self._find_best_match(actual)

        pred_group_from_category = self.category_to_group.get(pred_category)
        actual_group_from_category = self.category_to_group.get(actual_category)

        final_pred_group = pred_group_from_text or pred_group_from_category
        final_actual_group = actual_group_from_text or actual_group_from_category

        if final_pred_group and final_actual_group and final_pred_group != final_actual_group:
            return self.reward_config['no_match']

        if pred_group_from_text and not actual_group_from_text and final_actual_group == pred_group_from_text:
            return self.reward_config['group_match']
            
        if actual_group_from_text and not pred_group_from_text and final_pred_group == actual_group_from_text:
            return self.reward_config['group_match']

        # 1. exact match
        if pred_norm == actual_norm:
            return self.reward_config['exact_match']
        
        # 2. semantic match
        if pred_norm in actual_norm or actual_norm in pred_norm:
            return self.reward_config['semantic_match']
        
        # 3. find category
        pred_category, pred_confidence = self._find_best_match(predicted)
        actual_category, actual_confidence = self._find_best_match(actual)
        
        if not pred_category or not actual_category:
            # fuzzy match
            similarity = SequenceMatcher(None, pred_norm, actual_norm).ratio()
            if similarity >= self.fuzzy_threshold:
                return similarity * self.reward_config['fuzzy_match']
            return self.reward_config['no_match']
        
        # 4. category match
        if pred_category == actual_category:
            base_score = self.reward_config['category_match']
            confidence_factor = min(pred_confidence, actual_confidence)
            return base_score + (self.reward_config['semantic_match'] - base_score) * confidence_factor
        
        # 5. group match
        pred_group = self.category_to_group.get(pred_category)
        actual_group = self.category_to_group.get(actual_category)
        
        if pred_group and actual_group and pred_group == actual_group:
            return self.reward_config['group_match']
        
        # 6. fuzzy match
        similarity = SequenceMatcher(None, pred_norm, actual_norm).ratio()
        if similarity >= self.fuzzy_threshold:
            return similarity * self.reward_config['fuzzy_match']
        
        return self.reward_config['no_match']
    

    def parse_anomaly_type_string(self, s: str) -> List[str]:
        """
        Convert anomaly-type string like:
            "scratch；scratch；scratch"
        into:
            ["scratch", "scratch", "scratch"]
        """

        if not isinstance(s, str):
            return []

        # 1️⃣ 统一中英文分隔符
        s = s.replace("；", ";").replace("，", ",").replace("、", ",")

        # 2️⃣ 使用正则按常见分隔符切分
        parts = re.split(r"[;,\|/]+", s)

        # 3️⃣ strip + 去空
        parts = [p.strip() for p in parts if p.strip()]
        return parts

        
    def type_reward(self, pred_list: List[str], gt_list: List[str]) -> float:
        """
        Multi-type reward (n-n) based on your single-type compute_reward().
        
        Args:
            gt_list: list of GT anomaly type phrases (one or more short phrases)
            pred_list: list of predicted anomaly type phrases
            
        Returns:
            reward in [0, 1]
        """
        if not isinstance(gt_list, list) or not isinstance(pred_list, list):
            return 0.0

        # 1) normalize + strip + remove empty
        gt_clean = [self._normalize_text(x) for x in gt_list if isinstance(x, str) and x.strip()]
        pr_clean = [self._normalize_text(x) for x in pred_list if isinstance(x, str) and x.strip()]

        # 2) deduplicate (keep one representative string per normalized phrase)
        #    (use dict to keep deterministic order)
        gt_unique_norm = list(dict.fromkeys(gt_clean))
        pr_unique_norm = list(dict.fromkeys(pr_clean))

        # If either side is empty, reward should be 0 in anomaly-type evaluation.
        if len(gt_unique_norm) == 0 or len(pr_unique_norm) == 0:
            return 0.0

        # 3) build all candidate pairs with their scores
        pairs: List[Tuple[float, int, int]] = []
        for pi, p_norm in enumerate(pr_unique_norm):
            for gi, g_norm in enumerate(gt_unique_norm):
                # feed normalized strings into your scorer
                s = self.compute_reward(p_norm, g_norm)
                if s > 0.0:
                    pairs.append((float(s), pi, gi))

        # 4) greedy 1-to-1 matching by score desc
        pairs.sort(key=lambda x: x[0], reverse=True)
        used_p = set()
        used_g = set()
        match_sum = 0.0

        for score, pi, gi in pairs:
            if pi in used_p or gi in used_g:
                continue
            used_p.add(pi)
            used_g.add(gi)
            match_sum += score

        # 5) normalize: penalize both over-prediction and under-prediction
        denom = max(len(gt_unique_norm), len(pr_unique_norm))
        if denom <= 0:
            return 0.0

        reward = match_sum / denom

        # numerical safety
        if reward < 0.0:
            return 0.0
        if reward > 1.0:
            return 1.0
        return reward
    
    def get_type_reward(self, pre_type:str, gt_type:str) -> float:
        pre_type_list = self.parse_anomaly_type_string(pre_type)
        gt_type_list = self.parse_anomaly_type_string(gt_type)
        type_reward = 0.0
        type_reward = self.type_reward(pre_type_list, gt_type_list)
        return type_reward


class RewardCalculator:
    def __init__(self):
        self.type_calc = AnomalyRewardCalculator()
        self.loc_calc = LocationRewardCalculator()
    def get_reward(self, predict: str, gt:str) -> float:
        # 得到最终的accuracy reward
        reward = 0.0
        gt_answer = re.search(r'<answer>(.*?)</answer>', gt).group(1)
        if gt_answer == "no":
            pre_answer = re.search(r'<answer>(.*?)</answer>', predict).group(1)

            if pre_answer == gt_answer:
                reward = 1.0
            else:
                reward = 0.0
        elif gt_answer == "yes":
            pre_answer = re.search(r'<answer>(.*?)</answer>', predict).group(1)
            if pre_answer == gt_answer:
                reward = 1.0
                pre_type = re.search(r'<type>(.*?)</type>', predict).group(1)
                gt_type = re.search(r'<type>(.*?)</type>', gt).group(1)
                # 计算类型的accuracy
                type_reward = 0.0
                type_reward = self.type_calc.get_type_reward(pre_type, gt_type)

                pre_location = re.search(r'<location>(.*?)</location>', predict).group(1)
                gt_location = re.search(r'<location>(.*?)</location>', gt).group(1)
                # 计算location的accuracy
                location_reward = 0.0
                location_reward = self.loc_calc.get_location_reward(pre_location, gt_location)
                reward = reward + (type_reward + location_reward) / 2 #这个地方和IAD-R1相同试一下
            else:
                reward = 0.0 # 只有在成功识别该图像为异常的情况才能进入后续判断
                pass
        else:
            reward = 0.0
        return reward

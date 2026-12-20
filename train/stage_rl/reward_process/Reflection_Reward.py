"""
如果模型恢复中包含<reflection>标签，进入这个函数；
传入的参数是<think>中的内容以及真实标签
"""
import re

def check_anomaly_with_no_visible_rule(text: str) -> int:
    """
    Return:
        1 -> anomaly
        0 -> normal
    """
    s = text.lower()

    # Explicit normal cases (highest priority)
    no_visible_pattern = r"\bno\s+visible\s+(defect|defects|anomaly|anomalies)\b"
    if re.search(no_visible_pattern, s):
        return 0  # normal

    # No related words → anomaly
    return 1


import re

def get_reflection_reward(predict: str, gt: str) -> float:
    """
    Reflection reward based on correctness change before/after reflection.

    Reward rules (aligned with Eq. 6 in the paper):
    - pre correct, post wrong   -> -1.0
    - pre wrong, post correct   -> +1.0
    - pre correct, post correct -> -0.5
    - pre wrong, post wrong     -> -0.5
    """

    # 1. 是否包含 reflection（没有反思直接 0 分）
    refl = re.search(r'<reflection>(.*?)</reflection>', predict)
    if refl is None:
        return 0.0

    # 2. 提取反思前的 think 内容
    think_text = re.search(r'<think>(.*?)</think>', predict).group(1)

    # 3. 提取反思后的 answer
    pred_ans = re.search(r'<answer>(.*?)</answer>', predict).group(1).strip().lower()

    # 4. 提取 GT
    gt_ans = re.search(r'<answer>(.*?)</answer>', gt).group(1).strip().lower()

    # 5. 反思前预测（基于 think 文本）
    y0 = check_anomaly_with_no_visible_rule(think_text)  # 1: anomaly, 0: normal

    # 6. 反思后预测（基于最终 answer）
    if pred_ans == "yes":
        y1 = 1
    elif pred_ans == "no":
        y1 = 0
    else:
        return 0.0

    # 7. GT
    if gt_ans == "yes":
        y = 1
    elif gt_ans == "no":
        y = 0
    else:
        return 0.0

    # 8. 奖励逻辑
    pre_correct = (y0 == y)
    post_correct = (y1 == y)

    if pre_correct and not post_correct:
        return -1.0
    elif not pre_correct and post_correct:
        return +1.0
    elif pre_correct and post_correct:
        return -0.5
    else:
        return -0.5

"""
这个地方的输入内容应该是从模型回复中提取得到的文本；以及相应的ground_truth
"""
import re

def format_reward(predict: str, gt: str) -> int:
    """
    Check whether the prediction format matches the required structure
    according to ground truth label.

    Args:
        predict: model output string
        gt: ground truth label, "yes" (anomaly) or "no" (normal)

    Returns:
        1 if format is correct, 0 otherwise
    """
    if not isinstance(predict, str):
        return 0

    s = predict.strip().lower()

    # basic required tags
    has_think = re.search(r"<think>.*?</think>", s, re.DOTALL)
    has_answer = re.search(r"<answer>.*?</answer>", s, re.DOTALL)
    has_reflection = re.search(r"<reflection>.*?</reflection>", s, re.DOTALL)
    has_type = re.search(r"<type>.*?</type>", s, re.DOTALL)
    has_location = re.search(r"<location>.*?</location>", s, re.DOTALL)

    # must have <think> and <answer>
    if not has_think or not has_answer:
        return 0

    # ---------- GT = normal ----------
    if gt == "no":
        # must NOT contain type or location
        if has_type or has_location:
            return 0

        # allowed:
        # <think><answer>
        # <think><reflection><answer>
        return 1

    # ---------- GT = anomaly ----------
    elif gt == "yes":
        # must contain type and location
        if not has_type or not has_location:
            return 0

        # check ordering constraints
        def tag_pos(tag):
            m = re.search(tag, s)
            return m.start() if m else -1

        pos_think = tag_pos(r"<think>")
        pos_reflection = tag_pos(r"<reflection>")
        pos_type = tag_pos(r"<type>")
        pos_location = tag_pos(r"<location>")
        pos_answer = tag_pos(r"<answer>")

        # ordering rules:
        # think must be first
        if pos_think > pos_type or pos_think > pos_answer:
            return 0

        # answer must be last
        if pos_answer < pos_type or pos_answer < pos_location:
            return 0

        # if reflection exists, it must be between think and type
        if has_reflection:
            if not (pos_think < pos_reflection < pos_type):
                return 0

        return 1

    else:
        raise ValueError(f"Invalid gt value: {gt}, expected 'yes' or 'no'.")

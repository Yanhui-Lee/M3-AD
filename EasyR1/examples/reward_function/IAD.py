from pathlib import Path
import sys
PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from train.stage_rl.reward_process.Accuracy_Reward import RewardCalculator
from train.stage_rl.reward_process.Reflection_Reward import get_reflection_reward
from train.stage_rl.reward_process.Format_Reward import format_reward

import re
from typing import Any


# Metadata
REWARD_NAME = "IAD"
REWARD_TYPE = "batch"

_CALC = RewardCalculator()

def consistency_reward(response: str, ground_truth: str):
    """
    Consistency: 判断模型输出的最终 answer 是否与推理/反思一致
    这里假设 RewardCalculator 已经封装好了逻辑
    """
    try:
        gt_answer = re.search(r"<answer>(.*?)</answer>", ground_truth).group(1).strip().lower()
        format_score = format_reward(response, gt_answer)
        return float(format_score)
    except Exception:
        # reward 函数必须是“不会炸训练”的
        return 0.0

def accuracy_reward(response: str, ground_truth: str) -> float:
    """
    Consistency: 判断模型输出的最终 answer 是否与推理/反思一致
    这里假设 RewardCalculator 已经封装好了逻辑
    """
    try:
        accuracy_score = _CALC.get_reward(response, ground_truth)
        return accuracy_score
    except Exception:
        # reward 函数必须是“不会炸训练”的
        return 0.0
def reflection_reward(response: str, ground_truth: str) -> float:
    """
    Reflection: 是否输出了正确/合理的 reflection（反思）
    """
    try:
        return float(get_reflection_reward(response, ground_truth))
    except Exception:
        return 0.0

def compute_score(reward_inputs: list[dict[str, Any]], format_weight: float = 0.1) -> list[dict[str, float]]:
    # 这个地方的输入【一个rollout样本，一个prompt的一个采样结果】和输出【列表长度和输入一致，每个元素都是dict[str,float]】都是一个list；
    """
    其中
    reward_input = {
        "response": str,        # 模型生成的文本（已经 decode）
        "ground_truth": str,    # data.answer_key 对应的内容
    }
    """
    scores = []
    for reward_input in reward_inputs:
        response = re.sub(r"\s*(<|>|/)\s*", r"\1", reward_input["response"])  # handle qwen2.5vl-32b format
        ground_truth = re.sub(r"\s*(<|>|/)\s*", r"\1", reward_input["ground_truth"])
        # 这个地方已经得到了比较纯粹的str了
        consistency_score = consistency_reward(response, ground_truth)
        accuracy_score = accuracy_reward(response, ground_truth)
        reflection_score = reflection_reward(response, ground_truth)
        scores.append(
            {
                "overall": 0.5 * consistency_score + accuracy_score + 0.5 * reflection_score,
                "format": consistency_score,
                "accuracy": accuracy_score,
                "reflection": reflection_score,

            }
        )

    return scores
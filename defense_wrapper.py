"""把单个防御组合成易比较的 light / medium / strong 模式。"""
import torch
from defenses import add_probability_noise, round_probabilities, temperature_scale, topk_probabilities


def defend_output(logits: torch.Tensor, mode: str = "medium", seed: int | None = None,
                  return_type: str = "probabilities"):
    """从 logits 构造对外输出。

    strong + label 是最少暴露的接口；若为了实验要求概率，则返回 top-1 one-hot 向量。
    """
    if mode not in {"light", "medium", "strong"}:
        raise ValueError("mode 必须是 light、medium 或 strong")
    if return_type not in {"probabilities", "label"}:
        raise ValueError("return_type 必须是 probabilities 或 label")
    if mode == "light":
        probs = round_probabilities(temperature_scale(logits, 1.5), 3)
    elif mode == "medium":
        probs = temperature_scale(logits, 2.0)
        probs = topk_probabilities(probs, 2)
        probs = round_probabilities(probs, 2)
        probs = add_probability_noise(probs, 0.01, seed)
    else:
        # top-1 one-hot 只公开赢家，等价于不公开完整置信度。
        labels = logits.argmax(dim=1)
        probs = torch.nn.functional.one_hot(labels, num_classes=logits.shape[1]).float()
    return probs.argmax(dim=1) if return_type == "label" else probs

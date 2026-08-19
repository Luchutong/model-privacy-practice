"""每个函数都直接展示一种输出防御，不隐藏关键计算。"""
import torch


def _renormalize(probs: torch.Tensor) -> torch.Tensor:
    sums = probs.sum(dim=1, keepdim=True)
    # 极端噪声下整行可能都被截为 0，此时退回均匀分布。
    fallback = torch.full_like(probs, 1.0 / probs.shape[1])
    return torch.where(sums > 0, probs / sums.clamp_min(1e-12), fallback)


def round_probabilities(probs: torch.Tensor, decimals: int = 2) -> torch.Tensor:
    """降低小数精度，减少外部观察者可利用的细粒度信息。"""
    scale = 10 ** decimals
    return _renormalize(torch.round(probs * scale) / scale)


def topk_probabilities(probs: torch.Tensor, k: int = 2, renormalize: bool = True) -> torch.Tensor:
    """只保留前 k 个类别概率，其余类别信息设为 0。"""
    if not 1 <= k <= probs.shape[1]:
        raise ValueError("k 必须在 1 到类别数之间")
    values, indices = torch.topk(probs, k=k, dim=1)
    kept = torch.zeros_like(probs).scatter(1, indices, values)
    return _renormalize(kept) if renormalize else kept


def temperature_scale(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """T>1 使分布变平，T<1 使分布更尖锐。"""
    if temperature <= 0:
        raise ValueError("temperature 必须大于 0")
    return torch.softmax(logits / temperature, dim=1)


def add_probability_noise(probs: torch.Tensor, std: float = 0.01, seed: int | None = None) -> torch.Tensor:
    """加高斯噪声后截断负数并重新归一化。"""
    if std < 0:
        raise ValueError("std 不能为负")
    if seed is not None:
        generator = torch.Generator(device=probs.device).manual_seed(seed)
        noise = torch.randn(probs.shape, generator=generator, device=probs.device, dtype=probs.dtype)
    else:
        noise = torch.randn_like(probs)
    return _renormalize(torch.clamp(probs + noise * std, min=0.0))

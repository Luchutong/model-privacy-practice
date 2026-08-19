"""同时衡量模型任务可用性与简单成员推断攻击效果。"""
import torch
from defense_wrapper import defend_output
from membership_attack import best_threshold_metrics


def accuracy_from_probs(probs: torch.Tensor, y: torch.Tensor) -> float:
    return (probs.argmax(dim=1) == y).float().mean().item()


def evaluate_mode(logits_train, logits_test, y_test, mode: str | None = None, seed: int = 42) -> dict:
    """mode=None 表示不做防御，直接返回原始 softmax 概率。"""
    raw_train, raw_test = torch.softmax(logits_train, 1), torch.softmax(logits_test, 1)
    if mode is None:
        train_probs, test_probs = raw_train, raw_test
        name = "none"
    else:
        train_probs = defend_output(logits_train, mode, seed=seed)
        test_probs = defend_output(logits_test, mode, seed=seed + 1)
        name = mode
    attack = best_threshold_metrics(train_probs, test_probs)
    return {"defense": name, "model_accuracy": accuracy_from_probs(test_probs, y_test),
            "agreement": (raw_test.argmax(1) == test_probs.argmax(1)).float().mean().item(),
            **attack, "train_probs": train_probs, "test_probs": test_probs}


def print_comparison(rows: list[dict]) -> None:
    print("\nDefense     Model Acc  Agreement  Attack Acc  Precision  Recall  F1")
    print("-" * 68)
    for r in rows:
        print(f"{r['defense']:<11} {r['model_accuracy']:.3f}      {r['agreement']:.3f}      "
              f"{r['accuracy']:.3f}       {r['precision']:.3f}      {r['recall']:.3f}   {r['f1']:.3f}")

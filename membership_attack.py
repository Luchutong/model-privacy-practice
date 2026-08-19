"""仅用于教学的置信度阈值成员推断基线，并非先进攻击。"""
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score


def membership_score(probs: torch.Tensor) -> torch.Tensor:
    """攻击者只把最大概率当作“像训练成员”的分数。"""
    return probs.max(dim=1).values


def predict_membership(scores: torch.Tensor, threshold: float) -> torch.Tensor:
    return (scores >= threshold).long()  # 1=预测成员，0=预测非成员


def evaluate_membership(train_probs: torch.Tensor, test_probs: torch.Tensor, threshold: float = 0.8) -> dict:
    # 平衡正负例，避免“全猜非成员”因测试样本更多而虚高 accuracy。
    test_probs = test_probs[:len(train_probs)]
    scores = torch.cat([membership_score(train_probs), membership_score(test_probs)])
    truth = torch.cat([torch.ones(len(train_probs)), torch.zeros(len(test_probs))]).long()
    predicted = predict_membership(scores, threshold)
    y_true, y_pred = truth.numpy(), predicted.numpy()
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"threshold": threshold, "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision, "recall": recall, "f1": f1,
            "auc": roc_auc_score(y_true, scores.numpy())}


def try_thresholds(train_probs: torch.Tensor, test_probs: torch.Tensor,
                   thresholds=(0.50, 0.60, 0.70, 0.80, 0.90)) -> list[dict]:
    return [evaluate_membership(train_probs, test_probs, t) for t in thresholds]


def best_threshold_metrics(train_probs: torch.Tensor, test_probs: torch.Tensor) -> dict:
    """从预先设定的简单网格中选最优阈值，便于演示防御前后变化。"""
    results = try_thresholds(train_probs, test_probs, tuple(np.arange(0.34, 1.02, 0.02)))
    return max(results, key=lambda item: item["accuracy"])

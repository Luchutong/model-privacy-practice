"""生成一个无需下载的小型三分类数据集。"""
import random
import numpy as np
import torch
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def set_seed(seed: int = 42) -> None:
    """固定随机性，方便学生重复实验和比较防御效果。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(seed: int = 42) -> dict:
    """返回 train/val/test 张量；test 对模型而言是从未见过的数据。"""
    set_seed(seed)
    x, y = make_classification(
        n_samples=1400, n_features=16, n_informative=10, n_redundant=2,
        n_classes=3, n_clusters_per_class=1, flip_y=0.04,
        class_sep=1.0, random_state=seed,
    )
    # 将一半数据留作完全未参与训练的 test，便于与成员样本比较。
    x_pool, x_test, y_pool, y_test = train_test_split(
        x, y, test_size=0.60, stratify=y, random_state=seed
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_pool, y_pool, test_size=0.50, stratify=y_pool, random_state=seed
    )
    # 只在训练集上拟合标准化器，避免测试集信息泄漏到训练流程。
    scaler = StandardScaler().fit(x_train)
    arrays = {
        "x_train": scaler.transform(x_train), "y_train": y_train,
        "x_val": scaler.transform(x_val), "y_val": y_val,
        "x_test": scaler.transform(x_test), "y_test": y_test,
    }
    data = {name: torch.tensor(value, dtype=torch.float32 if name.startswith("x") else torch.long)
            for name, value in arrays.items()}
    data["input_dim"] = data["x_train"].shape[1]
    data["num_classes"] = 3
    return data

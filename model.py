"""一个刻意保持很小、易读的 MLP 分类器。"""
import torch.nn as nn


class SmallMLP(nn.Module):
    """最后一层输出 logits；不要在这里写 softmax。

    CrossEntropyLoss 直接接收 logits，只有展示或对外返回概率时才做 softmax。
    """

    def __init__(self, input_dim: int, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)

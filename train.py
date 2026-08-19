"""训练与推理的最小实现。"""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_model(model, x_train, y_train, x_val, y_val, epochs: int = 45,
                batch_size: int = 64, learning_rate: float = 1e-3, verbose: bool = True):
    """用小批量 Adam 训练。较小训练集有意让成员攻击现象更容易观察。"""
    device = get_device()
    model.to(device)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    loss_fn, optimizer = nn.CrossEntropyLoss(), torch.optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            logits = model(xb.to(device))
            loss = loss_fn(logits, yb.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == epochs):
            val_pred = predict_logits(model, x_val).argmax(dim=1)
            print(f"epoch {epoch:02d}/{epochs} | loss={loss.item():.4f} | val_acc={(val_pred == y_val).float().mean().item():.3f}")
    return model


def predict_logits(model, x: torch.Tensor) -> torch.Tensor:
    """eval 关闭训练期行为（如 dropout）；no_grad 节省推理时的梯度计算。"""
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        return model(x.to(device)).cpu()


def predict_probabilities(model, x: torch.Tensor) -> torch.Tensor:
    return torch.softmax(predict_logits(model, x), dim=1)

"""黑盒查询 -> 查询响应集 -> 替代模型：一个很小的模型抽取概念演示。"""
import torch
from torch.utils.data import DataLoader, TensorDataset
from data_utils import load_data, set_seed
from model import SmallMLP
from train import predict_logits, train_model


def train_surrogate(x_query, target_probs, input_dim, num_classes, soft_labels: bool = True):
    """soft_labels=True 用概率作监督；False 时只用 target 的类别标签。"""
    surrogate = SmallMLP(input_dim, num_classes)
    if not soft_labels:
        return train_model(surrogate, x_query, target_probs.argmax(1), x_query, target_probs.argmax(1),
                           epochs=35, verbose=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    surrogate.to(device).train()
    loader = DataLoader(TensorDataset(x_query, target_probs), batch_size=64, shuffle=True)
    optimizer = torch.optim.Adam(surrogate.parameters(), lr=1e-3)
    # KL 散度令替代模型学习目标模型完整的概率分布。
    for _ in range(35):
        for xb, target_p in loader:
            output_log_p = torch.log_softmax(surrogate(xb.to(device)), dim=1)
            loss = torch.nn.functional.kl_div(output_log_p, target_p.to(device), reduction="batchmean")
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    return surrogate


def run_extraction_demo(soft_labels: bool = True) -> None:
    """攻击者不知道权重，只能带输入向 target 查询输出。"""
    set_seed(42)
    data = load_data()
    target = SmallMLP(data["input_dim"], data["num_classes"])
    train_model(target, data["x_train"], data["y_train"], data["x_val"], data["y_val"], verbose=False)
    # 这里的 query 样本来自未标注的近似输入分布；攻击者收集目标响应作为标签。
    x_query = torch.randn(450, data["input_dim"])
    target_probs = torch.softmax(predict_logits(target, x_query), dim=1)
    surrogate = train_surrogate(x_query, target_probs, data["input_dim"], data["num_classes"], soft_labels)
    x_eval = data["x_test"]
    target_pred = predict_logits(target, x_eval).argmax(1)
    surrogate_pred = predict_logits(surrogate, x_eval).argmax(1)
    fidelity = (target_pred == surrogate_pred).float().mean().item()
    kind = "soft-label（完整概率）" if soft_labels else "hard-label（仅类别）"
    print(f"抽取模式: {kind}")
    print(f"查询集 shape: {tuple(x_query.shape)}，目标/替代预测一致率（fidelity）: {fidelity:.3f}")
    print("这不是完整的窃取攻击；它只说明更详细的输出可提供更丰富的监督信号。")


if __name__ == "__main__":
    run_extraction_demo(soft_labels=True)

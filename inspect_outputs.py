"""把一批模型输出按从 logits 到预测类别的顺序打印出来。"""
import torch
from train import predict_logits


def inspect_outputs(model, x: torch.Tensor, y: torch.Tensor, count: int = 3) -> None:
    logits = predict_logits(model, x[:count])
    probs = torch.softmax(logits, dim=1)
    for i in range(len(logits)):
        print(f"\nSample {i}")
        print(f"True label: {y[i].item()}")
        print("Logits:", [round(v, 3) for v in logits[i].tolist()])
        print("Probabilities:", [round(v, 3) for v in probs[i].tolist()])
        print(f"Prediction: {probs[i].argmax().item()}")
        print(f"Confidence: {probs[i].max().item():.3f}")


if __name__ == "__main__":
    # 让本文件也可独立运行；main.py 会复用同一个打印函数。
    from data_utils import load_data, set_seed
    from model import SmallMLP
    from train import train_model
    set_seed(42)
    data = load_data()
    demo_model = SmallMLP(data["input_dim"], data["num_classes"])
    train_model(demo_model, data["x_train"], data["y_train"], data["x_val"], data["y_val"], verbose=False)
    inspect_outputs(demo_model, data["x_test"], data["y_test"])

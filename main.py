"""项目的一键入口：训练、观察原始输出、攻击基线和防御比较。"""
from data_utils import load_data, set_seed
from evaluate import evaluate_mode, print_comparison
from inspect_outputs import inspect_outputs
from model import SmallMLP
from train import predict_logits, train_model


def main() -> None:
    set_seed(42)
    data = load_data()
    print("数据形状（训练/验证/测试）:", data["x_train"].shape, data["x_val"].shape, data["x_test"].shape)
    model = SmallMLP(data["input_dim"], data["num_classes"])
    train_model(model, data["x_train"], data["y_train"], data["x_val"], data["y_val"])
    logits_train = predict_logits(model, data["x_train"])
    logits_test = predict_logits(model, data["x_test"])
    print(f"\n原始测试准确率: {(logits_test.argmax(1) == data['y_test']).float().mean().item():.3f}")
    print("\n原始输出观察（input → logits → softmax probabilities → argmax）：")
    inspect_outputs(model, data["x_test"], data["y_test"])
    rows = [evaluate_mode(logits_train, logits_test, data["y_test"], None)]
    baseline = rows[0]
    print(f"\n成员推断教学基线：最佳阈值={baseline['threshold']:.2f}，"
          f"attack accuracy={baseline['accuracy']:.3f}，AUC={baseline['auc']:.3f}")
    rows += [evaluate_mode(logits_train, logits_test, data["y_test"], mode) for mode in ("light", "medium", "strong")]
    print_comparison(rows)
    print("\n提示：此置信度阈值攻击只是教学基线，不能代表真实系统的安全性。")


if __name__ == "__main__":
    main()

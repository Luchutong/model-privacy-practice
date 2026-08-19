"""独立运行：比较完整概率与 top-k 对攻击的影响。"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from data_utils import load_data, set_seed
from defenses import topk_probabilities
from membership_attack import best_threshold_metrics
from model import SmallMLP
from train import predict_probabilities, train_model

set_seed(42); d = load_data(); m = SmallMLP(d["input_dim"], d["num_classes"])
train_model(m, d["x_train"], d["y_train"], d["x_val"], d["y_val"], verbose=False)
a, b = predict_probabilities(m, d["x_train"]), predict_probabilities(m, d["x_test"])
for k in (3, 2, 1):
    x, y = topk_probabilities(a, k), topk_probabilities(b, k)
    r = best_threshold_metrics(x, y)
    print(f"top-{k}: sample={[round(v, 3) for v in y[0].tolist()]} attack_acc={r['accuracy']:.3f}, F1={r['f1']:.3f}")
print("top-1 的 one-hot 概率向量仍会泄露赢家；仅返回 label 是更清楚的接口约束。")

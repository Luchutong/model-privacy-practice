"""独立运行：比较概率四舍五入的精度与成员攻击结果。"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from data_utils import load_data, set_seed
from defenses import round_probabilities
from membership_attack import best_threshold_metrics
from model import SmallMLP
from train import predict_probabilities, train_model

set_seed(42); d = load_data(); m = SmallMLP(d["input_dim"], d["num_classes"])
train_model(m, d["x_train"], d["y_train"], d["x_val"], d["y_val"], verbose=False)
a, b = predict_probabilities(m, d["x_train"]), predict_probabilities(m, d["x_test"])
print("原始样本概率:", [round(v, 5) for v in b[0].tolist()])
for decimals in (None, 3, 2, 1):
    x, y = (a, b) if decimals is None else (round_probabilities(a, decimals), round_probabilities(b, decimals))
    r = best_threshold_metrics(x, y)
    label = "no rounding" if decimals is None else f"{decimals} decimals"
    print(f"{label:<13} sample={[round(v, 3) for v in y[0].tolist()]} attack_acc={r['accuracy']:.3f}, F1={r['f1']:.3f}")

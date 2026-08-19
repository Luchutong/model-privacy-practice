"""独立运行：比较多种高斯噪声强度。"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from data_utils import load_data, set_seed
from defenses import add_probability_noise
from membership_attack import best_threshold_metrics
from model import SmallMLP
from train import predict_probabilities, train_model

set_seed(42); d = load_data(); m = SmallMLP(d["input_dim"], d["num_classes"])
train_model(m, d["x_train"], d["y_train"], d["x_val"], d["y_val"], verbose=False)
a, b = predict_probabilities(m, d["x_train"]), predict_probabilities(m, d["x_test"])
for std in (0.0, 0.005, 0.01, 0.03, 0.05):
    x, y = add_probability_noise(a, std, 42), add_probability_noise(b, std, 43)
    r = best_threshold_metrics(x, y)
    acc = (y.argmax(1) == d["y_test"]).float().mean().item()
    print(f"std={std:<5} test_acc={acc:.3f} attack_acc={r['accuracy']:.3f} sample_sum={y[0].sum():.3f}")

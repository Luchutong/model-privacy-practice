"""独立运行：直观看温度如何改变同一组 logits 的分布。"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from data_utils import load_data, set_seed
from defenses import temperature_scale
from model import SmallMLP
from train import predict_logits, train_model

set_seed(42); d = load_data(); m = SmallMLP(d["input_dim"], d["num_classes"])
train_model(m, d["x_train"], d["y_train"], d["x_val"], d["y_val"], verbose=False)
logits = predict_logits(m, d["x_test"][:3])
print("同一批 logits:", [[round(v, 3) for v in row] for row in logits.tolist()])
for t in (0.5, 1.0, 2.0, 5.0):
    probs = temperature_scale(logits, t)
    print(f"T={t:<3}: {[round(v, 3) for v in probs[0].tolist()]}")
print("T>1 更平坦；T<1 更尖锐。温度并不保证隐藏预测类别。")

"""独立运行：观察训练样本和未见样本的置信度并测试多个阈值。"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from data_utils import load_data, set_seed
from membership_attack import membership_score, try_thresholds
from model import SmallMLP
from train import predict_probabilities, train_model

set_seed(42); d = load_data(); m = SmallMLP(d["input_dim"], d["num_classes"])
train_model(m, d["x_train"], d["y_train"], d["x_val"], d["y_val"], verbose=False)
train_p, test_p = predict_probabilities(m, d["x_train"]), predict_probabilities(m, d["x_test"])
train_s, test_s = membership_score(train_p), membership_score(test_p)
print(f"平均置信度: train={train_s.mean():.3f}, test={test_s.mean():.3f}")
print(f"例子: train sample confidence = {train_s[0]:.2f}; test sample confidence = {test_s[0]:.2f}")
print("训练集较小、模型略有过拟合是有意设置，仅帮助看清教学现象。")
for r in try_thresholds(train_p, test_p):
    print(f"t={r['threshold']:.2f} acc={r['accuracy']:.3f} precision={r['precision']:.3f} recall={r['recall']:.3f} F1={r['f1']:.3f} AUC={r['auc']:.3f}")

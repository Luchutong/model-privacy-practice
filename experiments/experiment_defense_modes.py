"""独立运行：按同一套指标比较 none/light/medium/strong。"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from data_utils import load_data, set_seed
from evaluate import evaluate_mode, print_comparison
from model import SmallMLP
from train import predict_logits, train_model

set_seed(42); d = load_data(); m = SmallMLP(d["input_dim"], d["num_classes"])
train_model(m, d["x_train"], d["y_train"], d["x_val"], d["y_val"], verbose=False)
lt, le = predict_logits(m, d["x_train"]), predict_logits(m, d["x_test"])
rows = [evaluate_mode(lt, le, d["y_test"], mode) for mode in (None, "light", "medium", "strong")]
print_comparison(rows)

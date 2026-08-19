# 模型输出隐私练习（PyTorch）

这是一个小型、可在 CPU 上运行的安全学习实验室。它关注一条很具体的链路：

```text
模型输出信息 → 可能的信息泄露 → 简单隐私攻击 → 输出防御 → 隐私-可用性权衡
```

它**不是**研究级攻击或生产安全方案。所有成员推断结果都只说明本次合成实验中，一个很简单的“最大置信度阈值”基线表现如何，不能据此断定任意模型是否安全。

## 1. 从输入到外部输出

```text
sample x
   ↓
target model
   ↓
logits（未归一化分数）
   ↓ softmax
probabilities（各类别概率，和为 1）
   ↓ defense（可选）
external user / attacker
```

- **logits**：模型最后一层的原始分数。`CrossEntropyLoss` 可以直接处理它，因此模型内部不应先做 softmax。
- **softmax / probability**：把 logits 变为 0 到 1 之间、总和为 1 的概率。
- **confidence**：这里指最大概率，例如 `[0.06, 0.93, 0.01]` 的置信度是 `0.93`。
- **predicted class**：最大概率所在的类别，即 `argmax`。
- **black-box query（黑盒查询）**：攻击者不知道参数，但能提交输入并观察标签或概率。

## 2. 成员推断：最小教学基线

```text
member sample（训练时看过）     → 有时置信度较高
non-member sample（从未看过）   → 有时置信度较低
```

项目把训练集当作正例（member）、测试集当作负例（non-member），以 `max(probabilities)` 为分数；若分数大于阈值就预测为成员。为避免测试集数量更多时“全猜非成员”虚高准确率，指标会取等量的测试样本与训练样本配对。代码会报告 accuracy、precision、recall、F1 和 AUC，并测试多组阈值。

这**并不总是成立**：训练充分、正则化良好或数据分布不同，训练/测试置信度可能很接近。本项目只使用 280 个训练样本（另有 280 个验证样本和 840 个未见测试样本），并配合稍有容量的 MLP，是为了让“过拟合可能放大泄露”这一现象更容易看见，而不是模拟真实攻击。

## 3. 模型抽取概念

```text
攻击者生成 query x → 目标模型输出概率/标签 → (x, 输出) 数据集 → 训练 surrogate
```

`extraction_demo.py` 分别说明两种监督：

- **soft-label**：得到完整概率，替代模型可学习“哪个非赢家类别也比较像”；信息更丰富。
- **hard-label**：只得到预测类别；信息更少，但仍能训练一个近似分类边界的模型。

输出越详细，通常给攻击者的监督信号越丰富；这不等于在每个设置下都能成功抽取模型。

## 4. 输出防御及数值直觉

- **概率四舍五入**：`[0.873421, 0.102938, 0.023641] → [0.87, 0.10, 0.02]`（之后会重新归一化）。小数精度减少，细粒度信号也减少。
- **top-k**：`[0.60,0.25,0.10,0.04,0.01]` 的 top-2 只保留前两项，再可归一化为约 `[0.706,0.294,0,0,0]`。top-1 one-hot 仍显式给出赢家；**只返回 label** 才是不返回概率的接口。
- **温度缩放**：`softmax(logits / T)`。`T=1` 正常；`T>1` 分布更平；`T<1` 更尖锐。它改变置信度，但不必然改变类别。
- **概率噪声**：加小型高斯噪声，负值截为 0 后重新归一化。噪声越大，输出越难精确利用，也越可能改错预测。

`defense_wrapper.py` 的组合策略：

| 模式 | 对外处理 | 目的 |
| --- | --- | --- |
| light | T=1.5 + 3 位小数 | 很小的信息减少 |
| medium | T=2 + top-2 + 2 位小数 + 小噪声 | 平衡演示 |
| strong | top-1；可直接返回 label | 最少暴露置信度 |

数值结果由实际运行生成，不预设“防御一定更安全”。特别是仅以最大概率作攻击分数时，top-1 one-hot 会让该教学攻击失去区分度；这反映的是攻击分数与接口的关系，不是安全证明。

## 5. 安装与运行

在本项目目录执行：

```bash
pip install -r requirements.txt
python main.py
```

单独运行实验：

```bash
python inspect_outputs.py
python experiments/experiment_membership.py
python experiments/experiment_rounding.py
python experiments/experiment_topk.py
python experiments/experiment_temperature.py
python experiments/experiment_noise.py
python experiments/experiment_defense_modes.py
python extraction_demo.py
```

项目会优先使用 CUDA（如果 PyTorch 可用），否则使用 CPU；没有外部数据下载。

## 6. 建议学习顺序与自问问题

1. `inspect_outputs.py`
   - logits 为什么可以有负数？
   - 为什么 softmax 后每行和为 1？
   - 预测类别与置信度分别来自哪里？
2. `experiment_membership.py`
   - 训练/测试平均置信度是否不同？
   - 阈值提高会怎样影响 precision 与 recall？
   - 为什么这不是通用攻击结论？
3. `experiment_rounding.py`
   - 小数位减少了哪些信息？
   - 归一化为何必要？
4. `experiment_topk.py`
   - top-1 向量和 label-only 有何不同？
   - 被置零的类别信息对攻击者意味着什么？
5. `experiment_temperature.py`
   - T 增大时最大概率如何变化？
   - 类别何时可能不变？
6. `experiment_noise.py`
   - 噪声如何改变准确率和攻击分数？
   - 为什么要截负数并归一化？
7. `experiment_defense_modes.py`
   - 哪种模式预测一致率最低？
   - 哪种模式使本教学攻击最难区分？
8. `extraction_demo.py`
   - 完整概率为何比标签提供更多监督？
   - fidelity 与真实标签准确率有什么区别？

后续可学习的方向包括更严谨的成员推断评估、差分隐私、对抗鲁棒性与联邦学习；这些都不在本入门项目的实现范围内。

## 文件地图

- `data_utils.py`：合成数据、切分、标准化和随机种子
- `model.py`、`train.py`：MLP、训练、logits/概率推理
- `inspect_outputs.py`：把输出链路打印出来
- `membership_attack.py`：玩具置信度攻击
- `defenses.py`、`defense_wrapper.py`：单项和组合防御
- `evaluate.py`：任务准确率、预测一致率和攻击指标
- `experiments/`：可分别运行的比较脚本

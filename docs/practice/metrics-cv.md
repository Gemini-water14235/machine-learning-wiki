# 评估指标与交叉验证

## 概念与直观理解

“如果你无法正确衡量它，就无法优化它。”在工业场景中，最常见的建模事故之一就是**盲目使用准确率（Accuracy）评估不平衡数据**：例如金融欺诈率仅为 0.1%，一个把所有交易都猜成“正常”的傻瓜模型也能轻松拿下 99.9% 的准确率，却毫无业务价值。

科学评估包含两个不可分割的维度：

1. **选对评估指标（Metrics）**：让离线打分与真实业务代价高度对齐；
2. **用对验证策略（Cross-Validation）**：在有限样本上获得低方差、零泄漏的泛化性能估计。

## 数学原理与核心指标

### 1. 二分类混淆矩阵与衍生指标

| 真实 \ 预测 | 预测为正（Positive） | 预测为负（Negative） |
| :--- | :---: | :---: |
| **实际为正** | 真正例 $TP$ | 假反例 $FN$（漏报） |
| **实际为负** | 假正例 $FP$（误报） | 真反例 $TN$ |

基于四个基础计数定义核心阈值依赖指标：

$$
\text{Precision (精确率)} = \frac{TP}{TP + FP}, \qquad
\text{Recall (召回率 / TPR)} = \frac{TP}{TP + FN}, \qquad
\text{FPR} = \frac{FP}{FP + TN}
$$

$$
F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}, \qquad
F_\beta = (1 + \beta^2)\frac{\text{Precision} \cdot \text{Recall}}{\beta^2 \cdot \text{Precision} + \text{Recall}}
$$

- 当漏报代价极高（如癌症筛查、高危风控）时，关注高 **Recall** 或 $F_2$；
- 当误报代价极高（如垃圾邮件拦截、自动化封号）时，关注高 **Precision** 或 $F_{0.5}$。

### 2. 阈值无关排序指标：ROC-AUC vs PR-AUC

- **ROC 曲线与 ROC-AUC**：横轴为假正率 $\text{FPR}$，纵轴为真正率 $\text{TPR}$。ROC-AUC 具有极佳的概率排序解释：**随机抽取一个正样本和一个负样本，模型给正样本打分高于负样本的概率**：

$$
\mathrm{AUC} = P\!\left(\hat{s}(\mathbf{x}^+) > \hat{s}(\mathbf{x}^-)\right)
$$

  当正负样本极度不平衡（如 1:1000）时，大量 $TN$ 会把 $\text{FPR} = \frac{FP}{FP+TN}$ 压得极小，导致 ROC-AUC 看起来虚高（如 0.98）而 Precision 实际极低。
- **PR 曲线与 PR-AUC（Average Precision, AP）**：横轴为 $\text{Recall}$，纵轴为 $\text{Precision}$，完全不依赖 $TN$。在**极度不平衡的稀有正类检测**（欺诈、广告点击、异常检测）中，PR-AUC 远比 ROC-AUC 更敏锐可靠。

### 3. 多分类平均方式与回归指标

- **Macro-F1**（各类 F1 等权平均，重视少数类）vs **Micro-F1**（先汇总全局 $TP/FP/FN$ 再计算，受大类主导）vs **Weighted-F1**（按类别样本占比加权）。
- **回归常用指标**：

| 指标 | 公式 | 特性与适用场景 |
| :--- | :--- | :--- |
| **MSE / RMSE** | $\frac{1}{n}\sum (y_i - \hat{y}_i)^2$ / $\sqrt{\text{MSE}}$ | 放大极端大误差，对异常值敏感，RMSE 与目标同量纲 |
| **MAE** | $\frac{1}{n}\sum |y_i - \hat{y}_i|$ | 对异常值鲁棒，优化目标是条件中位数 |
| **MAPE** | $\frac{1}{n}\sum \left|\frac{y_i - \hat{y}_i}{y_i}\right|$ | 相对百分比误差，但 $y_i \approx 0$ 时会爆炸 |
| **决定系数 $R^2$** | $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | 衡量比均值基线多解释了多少方差（测试集上可为负） |

### 4. 交叉验证策略选型

| 数据形态 | 推荐切分策略 | 关键原因 |
| :--- | :--- | :--- |
| 常规独立回归数据 | $K$-Fold CV（$K=5$ 或 $10$） | 充分利用样本，降低单次划分方差 |
| 分类 / 类别不平衡数据 | **Stratified $K$-Fold** | 确保每一折的正负类比例与全量一致 |
| 存在分组结构（同一用户/病人多条记录） | **Group $K$-Fold** | 防止同一用户同时出现在训练集和验证集造成实体泄漏 |
| 时间序列 / 未来预测任务 | **TimeSeriesSplit（滚动时间窗）** | 严守因果律：永远只用过去训练、预测未来 |

## 代码示例（防泄漏分层交叉验证与多指标综合评估）

```python
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import numpy as np

X, y = make_classification(
    n_samples=3000, n_features=20, weights=[0.95, 0.05], random_state=42
)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_probs = np.zeros(len(y))

for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=fold)
    clf.fit(X[tr_idx], y[tr_idx])
    oof_probs[va_idx] = clf.predict_proba(X[va_idx])[:, 1]

print(f"OOF ROC-AUC : {roc_auc_score(y, oof_probs):.4f}")
print(f"OOF PR-AUC  : {average_precision_score(y, oof_probs):.4f}")
print(f"OOF F1@0.5  : {f1_score(y, oof_probs >= 0.5):.4f}")
```

## 常见坑点与防数据泄漏清单

!!! danger "数据泄漏（Data Leakage）高危红线"
    以下任意一条都会让离线验证指标虚高、线上效果雪崩：

    1. **先全局标准化/填补缺失/过采样（SMOTE），再做交叉验证切分**：验证集的均值、方差或合成邻居信息已经渗透进了训练集。**铁律**：所有预处理与采样都必须放进 `Pipeline`，在每一折内部仅对 `train_fold` 执行 `fit`。
    2. **目标泄漏（Target Leakage）**：误把“未来才知道的字段”放进特征（例如用“是否已发催收短信”去预测“用户是否违约”）。
    3. **时间穿越**：对时序金融/销量数据使用随机打乱的 `KFold`，导致模型用周三和周五的数据“插值预测”周四。
    4. **阈值直接在测试集上精调**：分类阈值（如最大化 F1 的最优阈值）属于模型超参数，必须在验证集或 OOF 预测上确定，再冻结应用到测试集。

- **扩展阅读**：*scikit-learn User Guide — Metrics and scoring / Cross-validation*；Takaya Saito & Marc Rehmsmeier, *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets* (PLOS ONE 2015)。

# 偏差-方差权衡与泛化

## 概念与直观理解

机器学习的终极目标不是在训练集上拿到 100% 准确率，而是追求在未见过的新数据上的**泛化能力（Generalization）**。当模型表现不佳时，盲目调参或换模型往往事倍功半；诊断问题的第一把手术刀就是**偏差-方差分解（Bias-Variance Decomposition）**：

- **偏差（Bias）**：模型期望预测与真实规律之间的系统性偏离。高偏差意味着模型太简单（**欠拟合 Underfitting**），连训练集本身的模式都没学明白；
- **方差（Variance）**：不同训练数据集采样导致的模型预测波动幅度。高方差意味着模型过于敏感（**过拟合 Overfitting**），把训练集里的随机噪声当成了规律死记硬背下来；
- **不可约噪声（Irreducible Noise）**：数据生成过程固有的随机误差，任何模型都无法消除。

## 数学原理与推导

假设真实数据生成过程为 $y = f(\mathbf{x}) + \varepsilon$，其中随机噪声满足 $\mathbb{E}[\varepsilon] = 0$、$\operatorname{Var}(\varepsilon) = \sigma_\varepsilon^2$，且与样本独立。记在随机训练集 $\mathcal{D}$ 上学得的模型为 $\hat{f}(\mathbf{x}; \mathcal{D})$，记其在不同训练集上的平均预测为 $\bar{f}(\mathbf{x}) = \mathbb{E}_{\mathcal{D}}[\hat{f}(\mathbf{x}; \mathcal{D})]$。

则在任意测试点 $\mathbf{x}$ 处，期望平方泛化误差可严格分解为三项之和：

$$
\mathbb{E}_{\mathcal{D}, \varepsilon}\!\left[ (y - \hat{f}(\mathbf{x}))^2 \right]
= \underbrace{\left( f(\mathbf{x}) - \bar{f}(\mathbf{x}) \right)^2}_{\text{Bias}^2(\mathbf{x})}
+ \underbrace{\mathbb{E}_{\mathcal{D}}\!\left[ (\hat{f}(\mathbf{x}) - \bar{f}(\mathbf{x}))^2 \right]}_{\text{Variance}(\mathbf{x})}
+ \underbrace{\sigma_\varepsilon^2}_{\text{不可约噪声}}
$$

??? note "严格证明：期望泛化误差的三项分解"
    为简洁起见，略去自变量 $\mathbf{x}$，将 $y - \hat{f}$ 拆分为 $(f - \hat{f}) + \varepsilon$：

    $$
    \mathbb{E}[(y - \hat{f})^2] = \mathbb{E}[(f - \hat{f})^2] + 2\mathbb{E}[(f - \hat{f})\varepsilon] + \mathbb{E}[\varepsilon^2]
    $$

    因测试噪声 $\varepsilon$ 与训练集 $\mathcal{D}$ 独立且零均值，交叉项 $2\mathbb{E}[f - \hat{f}]\mathbb{E}[\varepsilon] = 0$，且 $\mathbb{E}[\varepsilon^2] = \sigma_\varepsilon^2$。再对第一项插入 $\bar{f}$：

    $$
    \begin{aligned}
    \mathbb{E}[(f - \hat{f})^2]
    &= \mathbb{E}\!\left[ \big((f - \bar{f}) + (\bar{f} - \hat{f})\big)^2 \right] \\
    &= (f - \bar{f})^2 + \mathbb{E}[(\bar{f} - \hat{f})^2] + 2(f - \bar{f})\underbrace{\mathbb{E}[\bar{f} - \hat{f}]}_{=\,0} \\
    &= \operatorname{Bias}^2 + \operatorname{Variance}
    \end{aligned}
    $$

    合并即得 $\mathbb{E}[(y - \hat{f})^2] = \operatorname{Bias}^2 + \operatorname{Variance} + \sigma_\varepsilon^2$。

!!! info "现代深度学习中的“双下降（Double Descent）”现象"
    经典统计学认为测试误差随模型复杂度增加呈 **U 型曲线**。然而在严重过参数化（参数量远超样本数）的现代神经网络中，当模型容量越过“插值阈值（训练误差刚降到 0）”继续增大时，测试误差往往会再次下降——这就是 **Double Descent**。其背后机制与梯度下降的隐式最小范数偏置（Implicit Regularization）密切相关，但并不推翻偏差-方差分解本身，而是说明“参数数量”不能简单等同于有效复杂度。

## 诊断矩阵与对策清单

在实践中，通过比较**人类/贝叶斯基准误差**、**训练集误差**与**验证集误差**，可快速定位瓶颈并采取针对性措施：

| 诊断状态 | 训练误差 | 验证误差 | 误差特征 | 优先改进手段 |
| :--- | :---: | :---: | :--- | :--- |
| **高偏差（欠拟合）** | 高 | 高（与训练接近） | 模型容量不足或特征表达力不够 | 1. 提高模型复杂度（更深/更宽网络、非线性核、Boosting）<br/>2. 增加高质量衍生特征<br/>3. 减弱正则化或延长训练轮次 |
| **高方差（过拟合）** | 极低 | 明显偏高（Gap 大） | 死记训练噪声，泛化差 | 1. **增加更多训练数据**或数据增强<br/>2. 加强正则化（$L_2$/Weight Decay、Dropout、早停、剪枝）<br/>3. 降维或删除高噪声特征<br/>4. 使用 Bagging / 模型集成 |
| **偏差方差双高** | 高 | 更高 | 兼有特征/架构缺陷与数据不足 | 先解决欠拟合压低训练误差，再加数据与正则化压低泛化 Gap |

## 代码示例（蒙特卡洛实验定量测量不同多项式阶数的偏差与方差）

```python
import numpy as np


def bias_variance_experiment(degrees=(1, 3, 9), n_trials: int = 200, n_train: int = 25) -> None:
    """在 y = sin(2*pi*x) + eps 上通过 200 次重采样精确估计不同阶数多项式的 Bias^2 与 Variance"""
    rng = np.random.default_rng(42)
    x_test = np.linspace(0.0, 1.0, 100)
    f_true = np.sin(2 * np.pi * x_test)
    noise_std = 0.2

    for deg in degrees:
        preds = np.zeros((n_trials, len(x_test)))
        for t in range(n_trials):
            x_tr = rng.uniform(0.0, 1.0, size=n_train)
            y_tr = np.sin(2 * np.pi * x_tr) + rng.normal(0.0, noise_std, size=n_train)
            coeffs = np.polyfit(x_tr, y_tr, deg)
            preds[t] = np.polyval(coeffs, x_test)

        mean_pred = preds.mean(axis=0)
        bias_sq = float(np.mean((mean_pred - f_true) ** 2))
        variance = float(np.mean(np.var(preds, axis=0)))
        total = bias_sq + variance + noise_std ** 2
        print(f"Degree={deg:2d} | Bias^2={bias_sq:.4f} | Var={variance:.4f} | Expected MSE={total:.4f}")


if __name__ == "__main__":
    bias_variance_experiment()
```

## 常见坑点与扩展阅读

!!! warning "常见坑点"
    1. **高偏差时盲目采集更多数据**：如果线性模型去拟合正弦波，即便把样本量从 1 千加到 1 千万，验证误差也几乎不会下降——加数据主要治**高方差**，不治高偏差。
    2. **把测试集当验证集反复调参**：每次看测试集分数并据此改模型，测试集就会逐渐变成“隐性训练集”，导致对泛化能力的评估严重乐观失真。
    3. **忽略训练/验证分布漂移（Distribution Shift）**：若训练集与验证集来自不同时间段或不同渠道，巨大的 Gap 可能并非纯过拟合，而是数据分布偏移，需引入独立“训练-验证集（Train-Dev Set）”拆分定位。

- **扩展阅读**：Andrew Ng, *Machine Learning Yearning*；Mikhail Belkin et al., *Reconciling modern machine-learning practice and the classical bias–variance trade-off* (PNAS 2019)。

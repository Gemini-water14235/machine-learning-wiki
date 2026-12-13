# 概率论与统计推断

## 概念与直观理解

真实世界的数据充满噪声与观测不确定性。概率论为机器学习提供了刻画不确定性的语言，而统计推断回答的核心问题是：**给定观测数据集 $\mathcal{D}$，如何估计模型参数 $\boldsymbol{\theta}$？**

两种最经典的参数估计范式构成了整个监督学习的统计基础：

- **极大似然估计（MLE，频率学派）**：寻找使当前观测数据出现概率最大的参数 $\boldsymbol{\theta}$；
- **最大后验估计（MAP，贝叶斯视角）**：在似然的基础上引入对参数的先验信念 $p(\boldsymbol{\theta})$，寻找后验概率最大的参数。令人惊艳的是，**MAP 中的负对数先验项天然等价于机器学习中的正则化项**。

## 数学原理与推导

### 1. 条件概率、全概率与贝叶斯定理

对于事件或随机变量 $A, B$：

$$
P(A \mid B) = \frac{P(A, B)}{P(B)} = \frac{P(B \mid A)P(A)}{P(B)}
$$

在参数推断语境下，将 $A$ 替换为参数 $\boldsymbol{\theta}$，将 $B$ 替换为数据集 $\mathcal{D}$：

$$
\underbrace{p(\boldsymbol{\theta} \mid \mathcal{D})}_{\text{后验 Posterior}} = \frac{\overbrace{p(\mathcal{D} \mid \boldsymbol{\theta})}^{\text{似然 Likelihood}} \cdot \overbrace{p(\boldsymbol{\theta})}^{\text{先验 Prior}}}{\underbrace{p(\mathcal{D})}_{\text{证据 Evidence}}}
$$

其中分母 $p(\mathcal{D}) = \int p(\mathcal{D} \mid \boldsymbol{\theta}) p(\boldsymbol{\theta}) \,\mathrm{d}\boldsymbol{\theta}$ 与待优化的 $\boldsymbol{\theta}$ 无关，因此在求极值时可作为归一化常数忽略。

### 2. 机器学习高频概率分布

| 分布 | 概率密度/质量函数 | 期望 / 方差 | 典型对应损失函数与模型 |
| :--- | :--- | :--- | :--- |
| 伯努利分布 $\operatorname{Bern}(p)$ | $p^y (1-p)^{1-y},\; y \in \{0,1\}$ | $p,\; p(1-p)$ | 二元交叉熵、逻辑回归 |
| 分类/多项分布 $\operatorname{Cat}(\mathbf{p})$ | $\prod_{k=1}^{K} p_k^{y_k}$ | $p_k,\; p_k(1-p_k)$ | 多类交叉熵、Softmax 分类 |
| 高斯分布 $\mathcal{N}(\mu, \sigma^2)$ | $\frac{1}{\sqrt{2\pi}\sigma}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$ | $\mu,\; \sigma^2$ | 均方误差（MSE）、岭回归先验 |
| 拉普拉斯分布 $\operatorname{Laplace}(\mu, b)$ | $\frac{1}{2b}\exp\!\left(-\frac{|x-\mu|}{b}\right)$ | $\mu,\; 2b^2$ | 平均绝对误差（MAE）、Lasso 先验 |

### 3. 极大似然估计（MLE）与最大后验估计（MAP）

假设样本 $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^{n}$ 独立同分布（i.i.d.），为了避免连乘导致浮点下溢并将乘积转化为求和，对似然取对数：

$$
\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} = \arg\max_{\boldsymbol{\theta}} \sum_{i=1}^{n} \log p(y^{(i)} \mid \mathbf{x}^{(i)}; \boldsymbol{\theta}) = \arg\min_{\boldsymbol{\theta}} \left( -\sum_{i=1}^{n} \log p(y^{(i)} \mid \mathbf{x}^{(i)}; \boldsymbol{\theta}) \right)
$$

即**最大化对数似然等价于最小化负对数似然（NLL）**。加入先验分布 $p(\boldsymbol{\theta})$ 后，MAP 目标为：

$$
\hat{\boldsymbol{\theta}}_{\mathrm{MAP}} = \arg\min_{\boldsymbol{\theta}} \left( -\sum_{i=1}^{n} \log p(y^{(i)} \mid \mathbf{x}^{(i)}; \boldsymbol{\theta}) - \log p(\boldsymbol{\theta}) \right)
$$

??? note "重要定理推导：为什么高斯噪声 + 高斯先验 = 岭回归（Ridge），拉普拉斯先验 = Lasso？"
    假设线性模型 $y^{(i)} = \mathbf{w}^\top \mathbf{x}^{(i)} + \varepsilon^{(i)}$，其中噪声 $\varepsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$ 独立同分布，则条件分布为：

    $$
    p(y^{(i)} \mid \mathbf{x}^{(i)}; \mathbf{w}) = \frac{1}{\sqrt{2\pi}\sigma} \exp\!\left( -\frac{(y^{(i)} - \mathbf{w}^\top \mathbf{x}^{(i)})^2}{2\sigma^2} \right)
    $$

    1. **MLE 推导**：去掉与 $\mathbf{w}$ 无关的常数，最小化负对数似然得到：

    $$
    \hat{\mathbf{w}}_{\mathrm{MLE}} = \arg\min_{\mathbf{w}} \frac{1}{2\sigma^2} \sum_{i=1}^{n} (y^{(i)} - \mathbf{w}^\top \mathbf{x}^{(i)})^2
    $$

    这正是**普通最小二乘（MSE）损失**。

    2. **高斯先验 → $L_2$ 正则（Ridge）**：假设权重各分量独立服从零均值高斯先验 $w_j \sim \mathcal{N}(0, \tau^2)$，则：

    $$
    -\log p(\mathbf{w}) = \frac{1}{2\tau^2} \|\mathbf{w}\|_2^2 + \text{const}
    $$

    代入 MAP 目标并同乘 $2\sigma^2$，令 $\lambda = \sigma^2 / \tau^2$，即得：

    $$
    \hat{\mathbf{w}}_{\mathrm{MAP}} = \arg\min_{\mathbf{w}} \left( \sum_{i=1}^{n} (y^{(i)} - \mathbf{w}^\top \mathbf{x}^{(i)})^2 + \lambda \|\mathbf{w}\|_2^2 \right)
    $$

    3. **拉普拉斯先验 → $L_1$ 正则（Lasso）**：若 $w_j \sim \operatorname{Laplace}(0, b)$，则 $-\log p(\mathbf{w}) = \frac{1}{b}\|\mathbf{w}\|_1 + \text{const}$，代入 MAP 即得 $L_1$ 正则化回归。由于拉普拉斯分布在 $0$ 处有尖峰，因此鼓励产生稀疏权重。

## 代码示例（Beta-二项共轭先验下的 MLE 与 MAP 对比）

在抛硬币（或点击率 CTR 预估）场景中，当观测样本很少时，MLE 容易给出极端估计（如 3 次点击中 3 次，估计 $p=1.0$），而引入 $\operatorname{Beta}(\alpha, \beta)$ 先验的 MAP 能有效平滑：

```python
import numpy as np


def compare_mle_map(heads: int, total: int, alpha: float = 2.0, beta: float = 2.0) -> None:
    """比较伯努利试验中的 MLE、MAP 与贝叶斯后验均值估计"""
    p_mle = heads / total
    # Beta(alpha, beta) 共轭后验为 Beta(alpha + heads, beta + tails)
    tails = total - heads
    p_map = (heads + alpha - 1) / (total + alpha + beta - 2)
    p_posterior_mean = (heads + alpha) / (total + alpha + beta)

    print(f"观测: {heads}/{total} | 先验: Beta({alpha}, {beta})")
    print(f"  MLE 估计       = {p_mle:.4f}")
    print(f"  MAP 估计       = {p_map:.4f}")
    print(f"  后验均值估计   = {p_posterior_mean:.4f}")


if __name__ == "__main__":
    compare_mle_map(heads=3, total=3)      # 小样本：先验显著防止过拟合
    compare_mle_map(heads=600, total=1000) # 大样本：似然主导，三者趋同
```

## MLE、MAP 与完全贝叶斯推断对比

| 推断范式 | 输出形式 | 优点 | 局限性 |
| :--- | :--- | :--- | :--- |
| **MLE** | 点估计 $\hat{\boldsymbol{\theta}}$ | 无需主观先验，大样本下具备一致性与渐近有效性 | 小样本下易过拟合（如零概率问题） |
| **MAP** | 点估计 $\hat{\boldsymbol{\theta}}$ | 融入先验知识（等价正则化），优化难度与 MLE 相当 | 仍只给出单点估计，无法刻画参数不确定性，且依赖参数化尺度 |
| **完全贝叶斯推断** | 后验分布 $p(\boldsymbol{\theta} \mid \mathcal{D})$ | 完整量化预测不确定性，天然抗过拟合 | 高维后验积分通常不可解析求解，需借助 MCMC 或变分推断（VI） |

## 常见坑点与扩展阅读

!!! warning "常见坑点"
    1. **独立同分布（i.i.d.）假设失效**：在时间序列、图数据或用户会话数据中，样本存在强相关性，直接套用 i.i.d. 似然与随机切分会严重高估模型表现。
    2. **MAP 的重参数化不不变性**：如果对参数做非线性变换 $\boldsymbol{\phi} = g(\boldsymbol{\theta})$，由于雅可比行列式因子，MAP 的极大值点可能随变量替换而改变，而 MLE 具有重参数化不变性。
    3. **数值下溢**：连乘概率极易下溢为 `0.0`，工程实现中必须全程在对数空间计算，并用 `log-sum-exp` 技巧计算归一化分母。

- **扩展阅读**：Christopher M. Bishop, *Pattern Recognition and Machine Learning (PRML)* 第 1–2 章；Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction*。

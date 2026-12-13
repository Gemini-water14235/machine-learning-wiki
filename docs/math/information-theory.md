# 信息论基础

## 概念与直观理解

信息论由香农（Claude Shannon）创立，最初用于刻画通信信道的数据压缩极限。在机器学习中，信息论的核心价值在于**严格度量“不确定性”以及两个概率分布之间的差异**：

- **自信息（Self-Information）**：越罕见的事件发生时，携带的信息量越大；
- **信息熵（Entropy）**：随机变量不确定性的平均度量；
- **交叉熵（Cross-Entropy）**：用预测分布 $Q$ 去编码真实分布 $P$ 所需的平均比特数；
- **KL 散度（KL Divergence）**：用 $Q$ 近似 $P$ 所带来的**额外信息损失**。

## 数学原理与推导

### 1. 自信息与香农熵

离散随机变量 $X \sim P$ 取值 $x$ 时的自信息定义为 $I(x) = -\log P(x)$（工程中常取自然对数 $\ln$，单位为 nat；取 $\log_2$ 时单位为 bit）。**香农熵**是自信息的期望：

$$
H(P) = \mathbb{E}_{x \sim P}[-\log P(x)] = -\sum_{x} P(x)\log P(x)
$$

连续分布对应的**微分熵**为 $h(p) = -\int p(x)\log p(x)\,\mathrm{d}x$（注意微分熵可为负数）。

- 当分布确定集中在某一点时（$P(x_0) = 1$），熵取最小值 $0$；
- 在有限支持集 $\{1, \dots, K\}$ 上，**均匀分布具有最大熵** $\log K$。

### 2. 交叉熵与 KL 散度

设真实分布为 $P$，模型预测分布为 $Q$，定义**交叉熵**为：

$$
H(P, Q) = -\sum_{x} P(x) \log Q(x)
$$

定义从 $Q$ 到 $P$ 的 **KL 散度（相对熵，Kullback–Leibler Divergence）**为：

$$
D_{\mathrm{KL}}(P \| Q) = \sum_{x} P(x) \log \frac{P(x)}{Q(x)} = \underbrace{-\sum_{x} P(x)\log Q(x)}_{H(P, Q)} - \underbrace{\left(-\sum_{x} P(x)\log P(x)\right)}_{H(P)}
$$

由此得到机器学习中最著名的恒等式之一：

$$
H(P, Q) = H(P) + D_{\mathrm{KL}}(P \| Q)
$$

由于真实数据分布的熵 $H(P)$ 与模型参数 $\boldsymbol{\theta}$ 无关，因此：**最小化交叉熵损失 $H(P, Q_{\boldsymbol{\theta}})$ 严格等价于最小化预测分布与真实分布之间的 KL 散度 $D_{\mathrm{KL}}(P \| Q_{\boldsymbol{\theta}})$，也等价于最大化样本对数似然（MLE）！**

??? note "证明：吉布斯不等式（$D_{\mathrm{KL}}(P \| Q) \ge 0$）"
    利用自然对数的基本凸不等式：对任意 $t > 0$，有 $\ln t \le t - 1$，当且仅当 $t = 1$ 时取等号。令 $t = \frac{Q(x)}{P(x)}$：

    $$
    -D_{\mathrm{KL}}(P \| Q) = \sum_{x} P(x) \ln \frac{Q(x)}{P(x)} \le \sum_{x} P(x) \left(\frac{Q(x)}{P(x)} - 1\right) = \sum_{x} Q(x) - \sum_{x} P(x) = 1 - 1 = 0
    $$

    因此 $D_{\mathrm{KL}}(P \| Q) \ge 0$，且等号成立当且仅当对所有 $x$ 均有 $P(x) = Q(x)$。这也同时证明了交叉熵下界定理：$H(P, Q) \ge H(P)$。

### 3. 前向 KL、反向 KL 与 JS 散度

KL 散度是**不对称**的（$D_{\mathrm{KL}}(P \| Q) \neq D_{\mathrm{KL}}(Q \| P)$），这在生成模型与知识蒸馏中会带来截然不同的行为：

- **前向 KL $D_{\mathrm{KL}}(P \| Q)$（Mean-Seeking / 覆盖模式）**：只要 $P(x) > 0$，$Q(x)$ 就不能接近 $0$，否则 $\log\frac{P}{Q} \to +\infty$。因此 $Q$ 倾向于拉宽自身以覆盖 $P$ 的所有峰（MLE 属于此类）。
- **反向 KL $D_{\mathrm{KL}}(Q \| P)$（Mode-Seeking / 锁峰模式）**：只要 $P(x) \approx 0$，$Q(x)$ 也必须趋近 $0$，因此 $Q$ 倾向于聚焦在 $P$ 的某一个主峰上（常见于变分推断 VI 与 RLHF KL 惩罚）。
- **JS 散度（Jensen–Shannon Divergence）**：通过引入中间分布 $M = \frac{1}{2}(P + Q)$ 构造对称且有界（$[0, \ln 2]$）的散度：

$$
D_{\mathrm{JS}}(P \| Q) = \frac{1}{2} D_{\mathrm{KL}}(P \| M) + \frac{1}{2} D_{\mathrm{KL}}(Q \| M)
$$

### 4. 互信息（Mutual Information）

互信息度量两个随机变量 $X, Y$ 之间的统计依赖程度，即联合分布与边缘分布乘积之间的 KL 散度：

$$
I(X; Y) = D_{\mathrm{KL}}\!\left(P(X, Y) \,\|\, P(X)P(Y)\right) = H(Y) - H(Y \mid X)
$$

在决策树（ID3/C4.5）中，特征分裂的**信息增益**本质上就是特征 $X$ 与类别标签 $Y$ 之间的经验互信息；在自监督对比学习（InfoNCE）中，优化目标正是最大化正样本表示之间的互信息下界。

## 代码示例（数值稳定的熵、交叉熵与 KL 散度）

```python
import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def entropy(p: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, 1.0)
    return float(-np.sum(p * np.log(p)))


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p_safe = np.clip(p, eps, 1.0)
    q_safe = np.clip(q, eps, 1.0)
    return float(np.sum(p_safe * np.log(p_safe / q_safe)))


def cross_entropy_from_logits(p_true: np.ndarray, logits: np.ndarray) -> float:
    """数值稳定的 log-softmax 交叉熵实现"""
    shifted = logits - np.max(logits)
    log_q = shifted - np.log(np.sum(np.exp(shifted)))
    return float(-np.sum(p_true * log_q))


if __name__ == "__main__":
    p = np.array([0.7, 0.2, 0.1])
    logits = np.array([2.0, 0.5, -0.2])
    q = softmax(logits)

    h_p = entropy(p)
    kl = kl_divergence(p, q)
    ce = cross_entropy_from_logits(p, logits)

    print(f"H(P)          = {h_p:.6f}")
    print(f"KL(P || Q)    = {kl:.6f}")
    print(f"H(P) + KL     = {h_p + kl:.6f}")
    print(f"H(P, Q)       = {ce:.6f}")
```

## 为什么分类任务用交叉熵而不用 MSE？

| 对比维度 | 均方误差（MSE + Sigmoid/Softmax） | 交叉熵（Cross-Entropy + Sigmoid/Softmax） |
| :--- | :--- | :--- |
| **凸性（线性模型）** | 非凸函数，存在多个局部极小值与平坦区 | 严格凸函数，保证收敛到全局最优 |
| **错误预测时的梯度** | 梯度含 $\sigma'(z) = \hat{y}(1-\hat{y})$ 因子，预测极错（$\hat{y}\to 0, y=1$）时梯度反而趋近 $0$（梯度饱和） | $\sigma'(z)$ 恰好被对数导数抵消，梯度为 $\hat{y} - y$，错得越离谱更新越快 |
| **概率解释** | 隐含高斯连续噪声假设，与离散类别不匹配 | 严格对应伯努利/多项分布的极大似然估计 |

## 常见坑点与扩展阅读

!!! warning "常见坑点"
    1. **误把 KL 散度当距离度量**：KL 散度不满足对称性与三角不等式，不能作为严格度量空间距离；且当 $P$ 与 $Q$ 支持集不重叠时，KL 会发散至 $+\infty$（这也是 Wasserstein 距离在 WGAN 中被引入的原因）。
    2. **直接对概率取 `log` 导致 `NaN`**：工程中永远优先使用框架内置的 `F.cross_entropy(logits, target)` 或 `BCEWithLogitsLoss`，它们在内部融合了 `log-sum-exp` 数值稳定化。
    3. **忽略对数底数**：理论论文有时用 $\log_2$（bit），PyTorch/TensorFlow 默认用自然对数 $\ln$（nat），比较数值大小前需统一底数（换算因子 $\ln 2 \approx 0.6931$）。

- **扩展阅读**：Thomas M. Cover & Joy A. Thomas, *Elements of Information Theory*；Ian Goodfellow et al., *Deep Learning* 第 3.13 节。

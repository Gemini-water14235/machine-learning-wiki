# 神经网络与反向传播

## 概念与直观理解

**多层感知机（Multilayer Perceptron, MLP）**通过交替堆叠“仿射线性变换 $\mathbf{W}\mathbf{x} + \mathbf{b}$”与“逐元素非线性激活函数 $\sigma(\cdot)$”，突破了单层感知机无法解决异或（XOR）等非线性问题的局限。根据**通用逼近定理（Universal Approximation Theorem）**，即便只含单个足够宽的隐藏层与非多项式激活函数，MLP 也能以任意精度逼近紧集上的任意连续函数。

而真正让百万至万亿参数神经网络得以高效训练的核心算法，是**反向传播（Backpropagation）**——本质上是在有向无环计算图上应用微积分链式法则的**反向模式自动微分（Reverse-Mode Automatic Differentiation）**，能在一次前向与一次反向遍历中同时算出标量损失对**所有**参数的精确梯度。

## 数学原理与推导

### 1. 前向传播与常见激活函数

对第 $l$ 层（$l = 1, \dots, L$），前向传播定义为：

$$
\mathbf{z}^{[l]} = \mathbf{W}^{[l]} \mathbf{a}^{[l-1]} + \mathbf{b}^{[l]}, \qquad \mathbf{a}^{[l]} = \sigma^{[l]}(\mathbf{z}^{[l]}), \qquad \mathbf{a}^{[0]} = \mathbf{x}
$$

| 激活函数 | 数学表达式 | 导数 / 特性 | 典型使用场景 |
| :--- | :--- | :--- | :--- |
| **Sigmoid** | $\frac{1}{1+e^{-x}}$ | $\sigma(x)(1-\sigma(x)) \le 0.25$，两端严重饱和且非零中心 | 二分类输出层、门控机制 |
| **Tanh** | $\frac{e^x - e^{-x}}{e^x + e^{-x}}$ | $1 - \tanh^2(x)$，零中心但仍存在饱和区 | RNN/LSTM 状态门控 |
| **ReLU** | $\max(0, x)$ | 正半轴恒为 $1$（缓解梯度消失），负半轴恒为 $0$（存在 Dead ReLU） | 经典 CNN 与 MLP 默认首选 |
| **GELU** | $x \cdot \Phi(x) \approx 0.5x\left(1+\tanh\sqrt{\frac{2}{\pi}}(x+0.044715x^3)\right)$ | 处处光滑非单调，在零附近平滑过渡 | Transformer（BERT / GPT / ViT） |
| **SwiGLU** | $(\operatorname{SiLU}(\mathbf{W}_1\mathbf{x})) \odot (\mathbf{W}_2\mathbf{x})$ | 门控线性单元，表达力与训练稳定性极强 | 现代大语言模型（LLaMA / Gemma / PaLM）FFN 层 |

### 2. 反向传播的矩阵递推公式

定义第 $l$ 层预激活值 $\mathbf{z}^{[l]}$ 的误差信号（局部敏感度）为 $\boldsymbol{\delta}^{[l]} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{[l]}}$。对批量大小为 $B$ 的矩阵形式 $\mathbf{Z}^{[l]} = \mathbf{A}^{[l-1]} \mathbf{W}^{[l]\top} + \mathbf{1}\mathbf{b}^{[l]\top}$（行表示样本）：

??? note "推导：反向传播四条核心方程"
    1. **输出层误差**（以 Softmax + 交叉熵为例）：

    $$
    \boldsymbol{\Delta}^{[L]} = \frac{\partial \mathcal{L}}{\partial \mathbf{Z}^{[L]}} = \frac{1}{B}(\hat{\mathbf{Y}} - \mathbf{Y})
    $$

    2. **误差向后传递（链式法则）**：

    $$
    \boldsymbol{\Delta}^{[l]} = \left(\boldsymbol{\Delta}^{[l+1]} \mathbf{W}^{[l+1]}\right) \odot \sigma'^{[l]}(\mathbf{Z}^{[l]})
    $$

    3. **权重与偏置梯度**：

    $$
    \frac{\partial \mathcal{L}}{\partial \mathbf{W}^{[l]}} = \left(\boldsymbol{\Delta}^{[l]}\right)^\top \mathbf{A}^{[l-1]}, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{b}^{[l]}} = \sum_{i=1}^{B} \boldsymbol{\Delta}_{i, :}^{[l]}
    $$

    观察递推式可以清楚看到：反向传播只需缓存前向传播时的中间激活值 $\mathbf{A}^{[l-1]}$ 与 $\mathbf{Z}^{[l]}$，整个反向过程的计算量仅为前向传播的约 $2\times$（与参数总数 $P$ 无关，而不是像有限差分法那样需要做 $P$ 次前向计算！）。

### 3. 梯度消失、梯度爆炸与方差保持初始化

从上述递推可知，深层网络的梯度包含 $L$ 个雅可比矩阵的连乘：

$$
\frac{\partial \mathbf{z}^{[L]}}{\partial \mathbf{z}^{[1]}} = \prod_{l=2}^{L} \operatorname{diag}\!\left(\sigma'(\mathbf{z}^{[l-1]})\right) \mathbf{W}^{[l]}
$$

若每层乘子的最大奇异值持续小于 $1$（例如 Sigmoid 导数最大仅 $0.25$），梯度随深度呈指数衰减导致**梯度消失**；反之若大于 $1$ 则呈指数增长导致**梯度爆炸**。

为在前向信号与反向梯度中保持方差稳定（$\operatorname{Var}(z^{[l]}) \approx \operatorname{Var}(z^{[l-1]})$），现代网络依赖科学的权重初始化：

- **Xavier / Glorot 初始化**（适用于线性/Tanh/Sigmoid）：$W_{ij} \sim \mathcal{N}\!\left(0, \frac{2}{n_{\mathrm{in}} + n_{\mathrm{out}}}\right)$；
- **He / Kaiming 初始化**（适用于 ReLU，因 ReLU 截断了一半负分布，方差减半需乘以 $2$ 补偿）：$W_{ij} \sim \mathcal{N}\!\left(0, \frac{2}{n_{\mathrm{in}}}\right)$。

## 算法实现（纯 NumPy 两层 MLP 前向与反向传播）

```python
import numpy as np


class TwoLayerMLP:
    """纯 NumPy 实现两层 ReLU + Softmax 分类网络（含 Kaiming 初始化）"""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.W1 = rng.standard_normal((d_in, d_hidden)) * np.sqrt(2.0 / d_in)
        self.b1 = np.zeros(d_hidden)
        self.W2 = rng.standard_normal((d_hidden, d_out)) * np.sqrt(1.0 / d_hidden)
        self.b2 = np.zeros(d_out)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_z = np.exp(shifted)
        return exp_z / exp_z.sum(axis=1, keepdims=True)

    def train_step(self, X: np.ndarray, y: np.ndarray, lr: float = 0.05) -> float:
        B = X.shape[0]
        # Forward
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        logits = a1 @ self.W2 + self.b2
        probs = self._softmax(logits)
        loss = float(-np.mean(np.log(np.clip(probs[np.arange(B), y], 1e-12, 1.0))))

        # Backward
        dlogits = probs.copy()
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= B

        dW2 = a1.T @ dlogits
        db2 = dlogits.sum(axis=0)

        da1 = dlogits @ self.W2.T
        dz1 = da1 * (z1 > 0)
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0)

        # SGD update
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        return loss


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 4))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)  # 非线性异或分类
    mlp = TwoLayerMLP(d_in=4, d_hidden=32, d_out=2)
    for step in range(1, 301):
        loss = mlp.train_step(X, y, lr=0.1)
        if step in (1, 100, 300):
            print(f"Step {step:3d} | Cross-Entropy Loss: {loss:.4f}")
```

## 前向模式 vs 反向模式自动微分

| 模式 | 一次传播计算内容 | 复杂度（函数 $f: \mathbb{R}^P \to \mathbb{R}^M$） | 适用场景 |
| :--- | :--- | :---: | :--- |
| **前向模式（JVP）** | 所有输出对**单个输入**的偏导 | $\mathcal{O}(P)$ 次前向 | 输入极少、输出极多（$P \ll M$） |
| **反向模式（VJP / Backprop）** | **单个输出**对所有输入的偏导 | $\mathcal{O}(M)$ 次反向（标量损失 $M=1$） | 深度学习标量损失优化（$P \gg M = 1$） |

## 常见坑点与扩展阅读

!!! warning "常见坑点"
    1. **全零初始化破坏对称性**：若将 $\mathbf{W}$ 全部初始化为 $0$（或相同常数），隐藏层所有神经元收到完全相同的前向信号与反向梯度，无论训练多久都会完全同步，网络退化为单神经元模型（偏置 $\mathbf{b}$ 可初始化为 $0$）。
    2. **反向传播显存瓶颈**：前向激活值必须缓存至反向传播结束，这是大模型训练显存占用远大于模型参数本身的主因；工程上常用 **Gradient Checkpointing（激活重计算）** 用时间换显存。
    3. **PyTorch 忘记清零梯度**：`optimizer.zero_grad(set_to_none=True)` 必须在每次 `loss.backward()` 前调用，否则梯度会跨步累加（当然，这一机制也被刻意用于 Gradient Accumulation 模拟大 Batch）。

- **扩展阅读**：Ian Goodfellow et al., *Deep Learning* 第 6 章；Andrej Karpathy, *micrograd*（100 行标量自动微分引擎教学仓库）。

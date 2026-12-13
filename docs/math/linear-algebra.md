# 线性代数与矩阵微积分

## 概念与直观理解

在机器学习中，单个样本是一个向量 $\mathbf{x} \in \mathbb{R}^d$，整个数据集是一个设计矩阵 $\mathbf{X} \in \mathbb{R}^{n \times d}$，线性层本质上是向量空间之间的线性映射。**线性代数**决定了数据如何变换与分解，而**矩阵微积分**则让我们能够以紧凑的向量化形式求出损失函数对百万乃至千亿级参数的梯度。

从几何视角看：

- **矩阵乘法 $\mathbf{A}\mathbf{x}$** 是对空间进行旋转、缩放与剪切的线性变换；
- **特征分解** 寻找在方阵变换下只伸缩不改变方向的“主轴”；
- **奇异值分解（SVD）** 将任意形状矩阵的线性变换拆解为“正交旋转 → 坐标轴缩放 → 再次正交旋转”三步。

## 数学原理与推导

### 1. 特征分解与谱定理

对于方阵 $\mathbf{A} \in \mathbb{R}^{d \times d}$，若存在非零向量 $\mathbf{v}$ 和标量 $\lambda$ 满足：

$$
\mathbf{A}\mathbf{v} = \lambda \mathbf{v}
$$

则称 $\lambda$ 为特征值，$\mathbf{v}$ 为对应的特征向量。

!!! abstract "实对称矩阵的谱定理（Spectral Theorem）"
    若 $\mathbf{A} = \mathbf{A}^\top \in \mathbb{R}^{d \times d}$ 为实对称矩阵（如协方差矩阵、Hessian 矩阵、核矩阵），则：

    1. $\mathbf{A}$ 的所有特征值均为实数；
    2. 存在一组标准正交特征向量组成正交矩阵 $\mathbf{Q}$（$\mathbf{Q}^\top \mathbf{Q} = \mathbf{I}$），使得：

    $$
    \mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top = \sum_{i=1}^{d} \lambda_i \mathbf{q}_i \mathbf{q}_i^\top
    $$

    其中 $\boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_d)$。此外，若所有 $\lambda_i \ge 0$，称 $\mathbf{A}$ 为**半正定矩阵**（$\mathbf{A} \succeq 0$）；若所有 $\lambda_i > 0$，称 $\mathbf{A}$ 为**正定矩阵**（$\mathbf{A} \succ 0$）。

### 2. 奇异值分解（SVD）与低秩近似

任意实矩阵 $\mathbf{X} \in \mathbb{R}^{n \times d}$（无需方阵）均可分解为：

$$
\mathbf{X} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top = \sum_{i=1}^{r} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top
$$

其中 $\mathbf{U} \in \mathbb{R}^{n \times n}$ 与 $\mathbf{V} \in \mathbb{R}^{d \times d}$ 均为正交矩阵，对角矩阵 $\mathbf{\Sigma} \in \mathbb{R}^{n \times d}$ 的非负对角元素 $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$ 称为**奇异值**，$r = \operatorname{rank}(\mathbf{X})$。

- $\mathbf{V}$ 的列向量是 $\mathbf{X}^\top \mathbf{X}$ 的特征向量，$\sigma_i^2$ 为对应的非零特征值；
- $\mathbf{U}$ 的列向量是 $\mathbf{X}\mathbf{X}^\top$ 的特征向量。

!!! abstract "Eckart–Young–Mirsky 定理（最佳低秩近似）"
    仅保留前 $k$ 个最大奇异值构造的截断矩阵 $\mathbf{X}_k = \sum_{i=1}^{k} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top$，在 Frobenius 范数与谱范数下均为 $\mathbf{X}$ 的最佳秩-$k$ 近似：

    $$
    \mathbf{X}_k = \arg\min_{\operatorname{rank}(\mathbf{B}) \le k} \|\mathbf{X} - \mathbf{B}\|_F
    $$

    这正是 PCA 降维、推荐系统矩阵分解与大模型 LoRA 低秩适配的核心理论基石。

### 3. 矩阵微积分核心法则（分母布局）

在分母布局下，标量 $f(\mathbf{x})$ 对向量 $\mathbf{x} \in \mathbb{R}^d$ 的梯度 $\nabla_{\mathbf{x}} f \in \mathbb{R}^d$ 满足一阶全微分恒等式：

$$
\mathrm{d}f = (\nabla_{\mathbf{x}} f)^\top \mathrm{d}\mathbf{x}, \qquad \mathrm{d}f = \operatorname{tr}\!\left(\left(\frac{\partial f}{\partial \mathbf{W}}\right)^\top \mathrm{d}\mathbf{W}\right)
$$

利用**微分与迹的技巧（Trace Trick）**可以系统推导出机器学习中几乎所有矩阵梯度公式：

| 函数 $f$ | 变量 | 梯度（分母布局） | 典型场景 |
| :--- | :---: | :--- | :--- |
| $f(\mathbf{x}) = \mathbf{a}^\top \mathbf{x}$ | $\mathbf{x}$ | $\mathbf{a}$ | 线性模型打分函数 |
| $f(\mathbf{x}) = \mathbf{x}^\top \mathbf{A} \mathbf{x}$ | $\mathbf{x}$ | $(\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$（对称时为 $2\mathbf{A}\mathbf{x}$） | $L_2$ 正则项、二次型损失 |
| $f(\mathbf{x}) = \|\mathbf{A}\mathbf{x} - \mathbf{b}\|_2^2$ | $\mathbf{x}$ | $2\mathbf{A}^\top(\mathbf{A}\mathbf{x} - \mathbf{b})$ | 最小二乘线性回归 |
| $f(\mathbf{W}) = \mathbf{a}^\top \mathbf{W} \mathbf{b}$ | $\mathbf{W}$ | $\mathbf{a}\mathbf{b}^\top$ | 双线性形式 |
| $f(\mathbf{W}) = \operatorname{tr}(\mathbf{A}\mathbf{W})$ | $\mathbf{W}$ | $\mathbf{A}^\top$ | 矩阵分解与注意力求导 |
| $f(\mathbf{W}) = \|\mathbf{W}\|_F^2$ | $\mathbf{W}$ | $2\mathbf{W}$ | 权重衰减（Weight Decay） |
| $f(\mathbf{A}) = \log \det(\mathbf{A})$（$\mathbf{A} \succ 0$） | $\mathbf{A}$ | $\mathbf{A}^{-\top} = \mathbf{A}^{-1}$ | 多元高斯极大似然估计 |

??? note "推导示例：利用迹技巧求线性层损失对权重矩阵 $\mathbf{W}$ 的梯度"
    设 $\mathbf{Y} = \mathbf{X}\mathbf{W}$，其中 $\mathbf{X} \in \mathbb{R}^{n \times d}$，$\mathbf{W} \in \mathbb{R}^{d \times m}$，标量损失 $\mathcal{L} = \mathcal{L}(\mathbf{Y})$，且已知上游梯度 $\mathbf{G} = \frac{\partial \mathcal{L}}{\partial \mathbf{Y}} \in \mathbb{R}^{n \times m}$。

    1. 写出全微分：

    $$
    \mathrm{d}\mathcal{L} = \operatorname{tr}(\mathbf{G}^\top \mathrm{d}\mathbf{Y}) = \operatorname{tr}(\mathbf{G}^\top \mathbf{X} \mathrm{d}\mathbf{W}) = \operatorname{tr}\!\left((\mathbf{X}^\top \mathbf{G})^\top \mathrm{d}\mathbf{W}\right)
    $$

    2. 对照 $\mathrm{d}\mathcal{L} = \operatorname{tr}\!\left((\frac{\partial \mathcal{L}}{\partial \mathbf{W}})^\top \mathrm{d}\mathbf{W}\right)$，直接读出：

    $$
    \frac{\partial \mathcal{L}}{\partial \mathbf{W}} = \mathbf{X}^\top \mathbf{G}
    $$

    同理，若对输入 $\mathbf{X}$ 求导，利用迹的循环不变性 $\operatorname{tr}(\mathbf{A}\mathbf{B}\mathbf{C}) = \operatorname{tr}(\mathbf{C}\mathbf{A}\mathbf{B})$：

    $$
    \mathrm{d}\mathcal{L} = \operatorname{tr}(\mathbf{G}^\top (\mathrm{d}\mathbf{X}) \mathbf{W}) = \operatorname{tr}(\mathbf{W}\mathbf{G}^\top \mathrm{d}\mathbf{X}) = \operatorname{tr}\!\left((\mathbf{G}\mathbf{W}^\top)^\top \mathrm{d}\mathbf{X}\right) \implies \frac{\partial \mathcal{L}}{\partial \mathbf{X}} = \mathbf{G}\mathbf{W}^\top
    $$

## 代码示例（SVD 低秩近似与数值梯度验证）

```python
import numpy as np


def low_rank_approx(X: np.ndarray, k: int) -> np.ndarray:
    """使用截断 SVD 计算矩阵 X 的最佳秩-k 近似"""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return (U[:, :k] * s[:k]) @ Vt[:k, :]


def verify_quadratic_grad() -> None:
    """通过中心差分验证 f(x) = x^T A x 的解析梯度"""
    rng = np.random.default_rng(42)
    A = rng.standard_normal((5, 5))
    x = rng.standard_normal(5)

    f = lambda v: float(v @ A @ v)
    analytic_grad = (A + A.T) @ x

    eps = 1e-6
    numeric_grad = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = eps
        numeric_grad[i] = (f(x + e) - f(x - e)) / (2 * eps)

    max_err = np.max(np.abs(analytic_grad - numeric_grad))
    print(f"Max gradient error: {max_err:.2e}")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 20))
    X_k = low_rank_approx(X, k=5)
    print(f"Frobenius relative error: {np.linalg.norm(X - X_k) / np.linalg.norm(X):.4f}")
    verify_quadratic_grad()
```

## 复杂度与数值计算对比

| 分解方法 | 适用矩阵 | 典型时间复杂度 | 数值稳定性与常见用途 |
| :--- | :--- | :---: | :--- |
| LU 分解 | 非奇异方阵 | $\mathcal{O}(d^3)$ | 求解线性方程组 $\mathbf{A}\mathbf{x} = \mathbf{b}$ |
| Cholesky 分解 | 对称正定阵 | $\mathcal{O}(\frac{1}{3}d^3)$ | 比 LU 快约 2 倍，高斯过程与岭回归首选 |
| 特征分解 | 对称方阵 | $\mathcal{O}(d^3)$ | 协方差矩阵分析、谱聚类 |
| 截断 SVD | 任意 $n \times d$ | $\mathcal{O}(\min(n^2 d, n d^2))$ | 数值最稳定，PCA、伪逆（Moore–Penrose）与病态回归首选 |

## 常见坑点与扩展阅读

!!! warning "工程与推导常见坑点"
    1. **不要直接显式求矩阵逆 $\mathbf{A}^{-1}$**：求解 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 时应使用 `np.linalg.solve(A, b)` 或 Cholesky/QR/SVD，而非 `np.linalg.inv(A) @ b`，后者既慢又容易放大条件数误差。
    2. **混淆分子布局与分母布局**：推导反向传播时先固定布局并做**维度检查（Shape Check）**，若发现转置对不上，立刻用中心差分数值梯度检查。
    3. **忘记矩阵非对称时的梯度项**：$\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$，仅当 $\mathbf{A} = \mathbf{A}^\top$ 时才简化为 $2\mathbf{A}\mathbf{x}$。

- **扩展阅读**：*The Matrix Cookbook*（Kaare Brandt Petersen & Michael Syskind Pedersen）；Gilbert Strang, *Introduction to Linear Algebra*。

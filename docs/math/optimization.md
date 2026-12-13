# 最优化方法

## 概念与直观理解

几乎所有机器学习模型的训练都可以写成一个最优化问题：在给定的参数空间 $\Theta$（可能附带等式或不等式约束）中，寻找使目标函数 $f(\boldsymbol{\theta})$ 最小的参数：

$$
\min_{\boldsymbol{\theta} \in \Theta} f(\boldsymbol{\theta})
$$

- 如果目标是**凸优化问题**（如线性回归、逻辑回归、SVM），任何局部最优解都是全局最优解，有完善的收敛保证；
- 如果目标是**非凸优化问题**（如深度神经网络），我们依赖一阶随机梯度法（SGD / AdamW）在海量高维鞍点与平坦极小值间高效寻优；
- 如果问题带有约束（如 SVM 的最大间隔约束），则借助**拉格朗日乘子法与 KKT 条件**将其转化为可求解的对偶问题。

## 数学原理与推导

### 1. 凸集合与凸函数

- **凸集合**：集合 $\mathcal{C}$ 中任意两点的连线段仍在 $\mathcal{C}$ 内，即 $\forall \mathbf{x}, \mathbf{y} \in \mathcal{C},\; \forall \alpha \in [0, 1]$，有 $\alpha \mathbf{x} + (1-\alpha)\mathbf{y} \in \mathcal{C}$。
- **凸函数**：定义在凸集上的函数 $f$ 满足：

$$
f(\alpha \mathbf{x} + (1-\alpha)\mathbf{y}) \le \alpha f(\mathbf{x}) + (1-\alpha)f(\mathbf{y})
$$

对于二阶连续可微函数，两个极具操作性的判定定理是：

1. **一阶条件**：$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top (\mathbf{y} - \mathbf{x})$（函数图像总位于切平面上方）；
2. **二阶条件**：对所有 $\mathbf{x}$，Hessian 矩阵半正定 $\nabla^2 f(\mathbf{x}) \succeq 0$。若 $\nabla^2 f(\mathbf{x}) \succeq \mu \mathbf{I}$（$\mu > 0$），则称 $f$ 为 **$\mu$-强凸函数**，具有唯一全局最小值。

### 2. 梯度下降法与二阶牛顿法

**梯度下降（Gradient Descent, GD）**沿负梯度方向迭代更新：

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \nabla f(\boldsymbol{\theta}_t)
$$

若 $f$ 满足 **$L$-光滑条件**（梯度 Lipschitz 连续，即 $\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x}-\mathbf{y}\|$），取步长 $\eta \le \frac{1}{L}$ 可保证函数值单调下降：

- 对一般凸函数，收敛速率为 $\mathcal{O}(1/T)$；
- 对 $\mu$-强凸且 $L$-光滑函数，取 $\eta = \frac{1}{L}$ 可得**线性收敛**：$f(\boldsymbol{\theta}_T) - f(\boldsymbol{\theta}^*) \le \left(1 - \frac{\mu}{L}\right)^T (f(\boldsymbol{\theta}_0) - f(\boldsymbol{\theta}^*))$。其中 $\kappa = L / \mu$ 为**条件数（Condition Number）**，条件数越大（等高线越狭长），普通梯度下降越容易呈“之字形”震荡。

**牛顿法（Newton's Method）**利用二阶泰勒展开构造局部二次近似并直接跳到近似抛物面的极小点：

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \left[\nabla^2 f(\boldsymbol{\theta}_t)\right]^{-1} \nabla f(\boldsymbol{\theta}_t)
$$

牛顿法在极小值附近具有**局部二次收敛**速度，且对特征尺度不敏感；但计算与求逆 $d \times d$ 的 Hessian 矩阵需要 $\mathcal{O}(d^3)$ 复杂度与 $\mathcal{O}(d^2)$ 显存，因此在大规模模型中常使用拟牛顿法（L-BFGS）或一阶自适应优化器（AdamW）替代。

### 3. 拉格朗日对偶与 KKT 条件

考虑一般带约束的原始问题（Primal Problem）：

$$
\begin{aligned}
\min_{\mathbf{x}} \quad & f(\mathbf{x}) \\
\text{s.t.} \quad & g_i(\mathbf{x}) \le 0, \quad i = 1, \dots, m \\
& h_j(\mathbf{x}) = 0, \quad j = 1, \dots, p
\end{aligned}
$$

引入拉格朗日乘子 $\boldsymbol{\alpha} \in \mathbb{R}_{\ge 0}^m$ 与 $\boldsymbol{\beta} \in \mathbb{R}^p$，构造**广义拉格朗日函数**：

$$
\mathcal{L}(\mathbf{x}, \boldsymbol{\alpha}, \boldsymbol{\beta}) = f(\mathbf{x}) + \sum_{i=1}^{m} \alpha_i g_i(\mathbf{x}) + \sum_{j=1}^{p} \beta_j h_j(\mathbf{x})
$$

则原始问题等价于 $\min_{\mathbf{x}} \max_{\boldsymbol{\alpha} \ge 0, \boldsymbol{\beta}} \mathcal{L}(\mathbf{x}, \boldsymbol{\alpha}, \boldsymbol{\beta})$，交换极大极小顺序得到**拉格朗日对偶问题**：

$$
\max_{\boldsymbol{\alpha} \ge 0, \boldsymbol{\beta}} \min_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \boldsymbol{\alpha}, \boldsymbol{\beta})
$$

弱对偶性（$d^* \le p^*$）恒成立；当原始问题为凸优化且满足 **Slater 条件**（存在严格可行内点使 $g_i(\mathbf{x}) < 0$）时，**强对偶性**成立（$d^* = p^*$），此时最优解 $(\mathbf{x}^*, \boldsymbol{\alpha}^*, \boldsymbol{\beta}^*)$ 充要地满足 **KKT 条件（Karush–Kuhn–Tucker Conditions）**：

1. **平稳性（Stationarity）**：$\nabla_{\mathbf{x}} \mathcal{L}(\mathbf{x}^*, \boldsymbol{\alpha}^*, \boldsymbol{\beta}^*) = \mathbf{0}$；
2. **原始可行性**：$g_i(\mathbf{x}^*) \le 0$，$h_j(\mathbf{x}^*) = 0$；
3. **对偶可行性**：$\alpha_i^* \ge 0$；
4. **互补松弛性（Complementary Slackness）**：$\alpha_i^* g_i(\mathbf{x}^*) = 0$（对每个 $i$，要么约束未激活 $\alpha_i^* = 0$，要么约束紧绷 $g_i(\mathbf{x}^*) = 0$——这正是 SVM 中只有少数样本成为“支持向量”的数学根源）。

## 代码示例（病态二次型上对比梯度下降、动量法与牛顿法）

```python
import numpy as np


def optimize_ill_conditioned() -> None:
    """在条件数 kappa=100 的二次函数 f(x) = 0.5 * x^T A x 上对比三种优化算法"""
    A = np.diag([1.0, 100.0])  # L = 100, mu = 1, kappa = 100
    x0 = np.array([10.0, 1.0])

    # 1. 普通梯度下降 (最大稳定步长接近 2/L = 0.02)
    x_gd = x0.copy()
    for _ in range(50):
        x_gd -= 0.018 * (A @ x_gd)

    # 2. 动量梯度下降 (Heavy-Ball Momentum)
    x_mom = x0.copy()
    v = np.zeros_like(x0)
    for _ in range(50):
        v = 0.8 * v + (A @ x_mom)
        x_mom -= 0.018 * v

    # 3. 牛顿法（纯二次型一步直达最优解）
    x_nt = x0 - np.linalg.solve(A, A @ x0)

    f = lambda x: 0.5 * float(x @ A @ x)
    print(f"初始损失 f(x0)    = {f(x0):.6f}")
    print(f"GD  (50 steps)    = {f(x_gd):.6e}")
    print(f"Mom (50 steps)    = {f(x_mom):.6e}")
    print(f"Newton (1 step)   = {f(x_nt):.6e}")


if __name__ == "__main__":
    optimize_ill_conditioned()
```

## 常见优化算法对比

| 算法 | 所需信息 | 单步计算复杂度 | 内存开销 | 适用规模与场景 |
| :--- | :---: | :---: | :---: | :--- |
| 批量梯度下降（GD） | 一阶全量梯度 | $\mathcal{O}(nd)$ | $\mathcal{O}(d)$ | 小规模凸优化 |
| 随机/小批量梯度下降（SGD） | 一阶小批量梯度 | $\mathcal{O}(Bd)$ | $\mathcal{O}(d)$ | 大规模训练、深度学习 |
| L-BFGS（拟牛顿） | 一阶梯度 + 近 $m$ 步历史 | $\mathcal{O}(md)$ | $\mathcal{O}(md)$ | 中等维度光滑凸优化（如 `sklearn` 逻辑回归默认求解器） |
| 牛顿法 | 一阶梯度 + Hessian | $\mathcal{O}(d^3)$ | $\mathcal{O}(d^2)$ | 低维高精度求解 |
| 近端梯度下降（Proximal GD） | 光滑项梯度 + 非光滑近端算子 | $\mathcal{O}(nd)$ | $\mathcal{O}(d)$ | 带 $L_1$ 稀疏约束问题（Lasso、ISTA/FISTA） |

## 常见坑点与扩展阅读

!!! warning "常见坑点"
    1. **特征未缩放导致条件数爆炸**：当一个特征量级为 $10^{-3}$ 而另一个为 $10^{4}$ 时，条件数 $\kappa$ 可达 $10^{14}$，一阶梯度法几乎无法收敛。务必先做标准化（Standardization）。
    2. **把驻点当成极小值点**：在非凸深度网络中，$\nabla f(\boldsymbol{\theta}) = \mathbf{0}$ 的点绝大多数是**鞍点（Saddle Point）**而非局部极小值点。
    3. **不可微点直接求导**：像 $L_1$ 正则 $|w|$ 或 ReLU $\max(0, x)$ 在零点不可微，理论上应使用**次梯度（Subgradient）**或近端算子（Soft-Thresholding）。

- **扩展阅读**：Stephen Boyd & Lieven Vandenberghe, *Convex Optimization*（斯坦福经典教材，免费电子版）；Sébastien Bubeck, *Convex Optimization: Algorithms and Complexity*。

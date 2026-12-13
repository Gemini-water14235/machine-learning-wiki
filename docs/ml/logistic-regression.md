# 逻辑回归与 Softmax

## 概念与直观理解

尽管名字带有“回归”，**逻辑回归（Logistic Regression）**实质上是经典的**线性概率分类模型**。直接用线性回归拟合 $\{0, 1\}$ 标签会面临输出越界（不在 $[0, 1]$ 内）且对远离决策边界的样本过度敏感的问题。

逻辑回归的核心思想是用线性函数 $z = \mathbf{w}^\top \mathbf{x} + b$ 去拟合事件发生的**对数几率（Log-Odds / Logit）** $\ln \frac{p}{1-p}$，再经由 Sigmoid 函数将实数域 $(-\infty, +\infty)$ 单调平滑地映射到概率区间 $(0, 1)$。推广到 $K$ 个互斥类别时，便得到 **Softmax 回归（多项逻辑回归）**。

## 数学原理与推导

### 1. 二分类逻辑回归与 Sigmoid 函数

定义 Sigmoid（Logistic）函数：

$$
\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma'(z) = \sigma(z)(1 - \sigma(z))
$$

模型预测正类概率为 $\hat{y} = P(y = 1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b)$，反解即得对数几率关系：

$$
\ln \frac{\hat{y}}{1 - \hat{y}} = \mathbf{w}^\top \mathbf{x} + b
$$

其决策边界为超平面 $\mathbf{w}^\top \mathbf{x} + b = 0$（当阈值为 $0.5$ 时）。

### 2. 极大似然推导与二元交叉熵损失

假设 $y^{(i)} \mid \mathbf{x}^{(i)} \sim \operatorname{Bern}(\hat{y}^{(i)})$，样本对数似然函数为：

$$
\ell(\mathbf{w}, b) = \sum_{i=1}^{n} \left[ y^{(i)} \log \hat{y}^{(i)} + (1 - y^{(i)}) \log(1 - \hat{y}^{(i)}) \right]
$$

取平均负对数似然（并加上可选的 $L_2$ 正则项），得到**二元交叉熵损失（Binary Cross-Entropy, BCE）**：

$$
J(\mathbf{w}, b) = -\frac{1}{n} \sum_{i=1}^{n} \left[ y^{(i)} \log \hat{y}^{(i)} + (1 - y^{(i)}) \log(1 - \hat{y}^{(i)}) \right] + \frac{\lambda}{2}\|\mathbf{w}\|_2^2
$$

??? note "推导：逻辑回归的梯度与凸性证明"
    令 $z^{(i)} = \mathbf{w}^\top \mathbf{x}^{(i)} + b$，$\hat{y}^{(i)} = \sigma(z^{(i)})$。对单个样本损失 $L^{(i)}$ 关于 $z^{(i)}$ 求导：

    $$
    \frac{\partial L^{(i)}}{\partial z^{(i)}} = -\left(\frac{y^{(i)}}{\hat{y}^{(i)}} - \frac{1 - y^{(i)}}{1 - \hat{y}^{(i)}}\right) \hat{y}^{(i)}(1 - \hat{y}^{(i)}) = \hat{y}^{(i)} - y^{(i)}
    $$

    因此整个批量的梯度具有与线性回归惊人一致的简洁形式：

    $$
    \nabla_{\mathbf{w}} J = \frac{1}{n} \mathbf{X}^\top (\hat{\mathbf{y}} - \mathbf{y}) + \lambda \mathbf{w}, \qquad \frac{\partial J}{\partial b} = \frac{1}{n} \sum_{i=1}^{n} (\hat{y}^{(i)} - y^{(i)})
    $$

    再求二阶导数得到 Hessian 矩阵（忽略常数 $1/n$）：

    $$
    \mathbf{H} = \mathbf{X}^\top \mathbf{S} \mathbf{X} + \lambda \mathbf{I}, \qquad \mathbf{S} = \operatorname{diag}\!\left(\hat{y}^{(1)}(1-\hat{y}^{(1)}), \dots, \hat{y}^{(n)}(1-\hat{y}^{(n)})\right)
    $$

    由于 $\hat{y}^{(i)}(1-\hat{y}^{(i)}) > 0$，对任意非零向量 $\mathbf{v}$ 均有 $\mathbf{v}^\top \mathbf{X}^\top \mathbf{S} \mathbf{X} \mathbf{v} = \|\mathbf{S}^{1/2}\mathbf{X}\mathbf{v}\|_2^2 \ge 0$。故 $J(\mathbf{w}, b)$ 是**全局凸函数**（$\lambda > 0$ 时严格凸），保证任何梯度/拟牛顿法均可收敛至全局最优解。

### 3. 多分类推广：Softmax 回归

面对 $K$ 分类问题，令参数矩阵 $\mathbf{W} \in \mathbb{R}^{d \times K}$、偏置 $\mathbf{b} \in \mathbb{R}^K$，计算 logits $\mathbf{z} = \mathbf{W}^\top \mathbf{x} + \mathbf{b}$，通过 **Softmax 函数**归一化为合法概率分布：

$$
P(y = k \mid \mathbf{x}) = \hat{y}_k = \frac{\exp(z_k)}{\sum_{j=1}^{K} \exp(z_j)}, \qquad k = 1, \dots, K
$$

对应多类交叉熵损失（记 one-hot 真实标签为 $\mathbf{y}$）：

$$
\mathcal{L}(\mathbf{z}, \mathbf{y}) = -\sum_{k=1}^{K} y_k \log \hat{y}_k
$$

同样满足极为优雅的梯度性质：$\frac{\partial \mathcal{L}}{\partial \mathbf{z}} = \hat{\mathbf{y}} - \mathbf{y}$。

!!! tip "数值稳定性：Log-Sum-Exp 技巧"
    直接计算 $\exp(z_k)$ 在 $z_k > 709$（float64）时会溢出为 `inf`。利用平移不变性，先减去最大值 $M = \max_j z_j$：

    $$
    \log \hat{y}_k = (z_k - M) - \log \sum_{j=1}^{K} \exp(z_j - M)
    $$

    这样所有指数项均满足 $\le 1$，彻底杜绝上溢和下溢。

## 算法实现

=== "NumPy 手写逻辑回归"

    ```python
    import numpy as np


    class LogisticRegressionNP:
        def __init__(self, lr: float = 0.1, n_iters: int = 1000, reg: float = 1e-2) -> None:
            self.lr = lr
            self.n_iters = n_iters
            self.reg = reg
            self.w: np.ndarray | None = None
            self.b: float = 0.0

        @staticmethod
        def _sigmoid(z: np.ndarray) -> np.ndarray:
            # 分段计算防止 exp(-z) 溢出
            return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))

        def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionNP":
            n, d = X.shape
            self.w = np.zeros(d)
            self.b = 0.0
            for _ in range(self.n_iters):
                p = self._sigmoid(X @ self.w + self.b)
                diff = p - y
                self.w -= self.lr * ((X.T @ diff) / n + self.reg * self.w)
                self.b -= self.lr * float(np.mean(diff))
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            return self._sigmoid(X @ self.w + self.b)

        def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
            return (self.predict_proba(X) >= threshold).astype(int)
    ```

=== "scikit-learn 工程调用"

    ```python
    from sklearn.datasets import load_breast_cancer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000),
    )
    clf.fit(X_tr, y_tr)
    print(f"Test Accuracy: {clf.score(X_te, y_te):.4f}")
    ```

## 逻辑回归与线性 SVM 对比

| 对比维度 | 逻辑回归（带 $L_2$ 正则） | 线性支持向量机（Linear SVM） |
| :--- | :--- | :--- |
| **损失函数** | 对数损失 $\log(1 + e^{-y f(\mathbf{x})})$ | 合页损失 $\max(0, 1 - y f(\mathbf{x}))$ |
| **概率输出** | 原生输出校准良好的后验概率 | 输出无校准的几何打分（需 Platt Scaling 校准） |
| **受远离边界样本影响** | 所有样本均贡献微小梯度 | 仅支持向量（间隔内及边界上样本）决定决策面 |
| **典型场景** | CTR 广告预估、风控评分卡、需概率校准的基线 | 追求最大安全间隔分类、高维文本分类 |

## 常见坑点与扩展阅读

!!! warning "常见坑点"
    1. **数据完全线性可分时无正则化的逻辑回归会发散**：若正负样本完全可分且 $\lambda = 0$，模型会把 $\|\mathbf{w}\|_2$ 推向 $+\infty$ 以让预测概率无限逼近 $0$ 和 $1$，导致严重过拟合。因此工业实现（如 `sklearn`）默认开启 $L_2$ 正则化。
    2. **混淆 `C` 与 $\lambda$**：`scikit-learn` 的 `LogisticRegression(C=...)` 中 `C` 是正则化强度的**倒数**（$C = 1/\lambda$），`C` 越小正则化越强。
    3. **Softmax 参数冗余性**：给所有类别的权重同时加上同一向量 $\mathbf{c}$，Softmax 输出不变。加入 $L_2$ 正则化后可自动消除该冗余并确保严格凸性。

- **扩展阅读**：周志华《机器学习》第 3 章（线性模型）；Andrew Ng, CS229 Lecture Notes（Generalized Linear Models）。

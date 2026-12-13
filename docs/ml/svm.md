# 支持向量机（SVM）

## 概念与直观理解

面对线性可分的二分类数据，存在无穷多条能够分开两类样本的超平面。**支持向量机（Support Vector Machine, SVM）**的直觉非常朴素：应该选择离两类最近样本都尽可能远的那一条“最宽街道”中心线，即**最大化几何间隔（Maximum Margin）**，这样模型对未知测试数据的扰动容忍度最高。

决定这条超平面位置的，仅仅是紧贴在街道两侧边缘的极少数样本——它们被称为**支持向量（Support Vectors）**。再结合**松弛变量（软间隔）**应对噪声，以及**核技巧（Kernel Trick）**隐式映射到高维空间，SVM 在深度学习兴起前长期统治中小规模非线性分类任务。

## 数学原理与推导

### 1. 硬间隔最大化的原始问题

设标签 $y^{(i)} \in \{-1, +1\}$，分离超平面为 $\mathbf{w}^\top \mathbf{x} + b = 0$。样本 $\mathbf{x}^{(i)}$ 到超平面的**几何间隔**为：

$$
\gamma^{(i)} = \frac{y^{(i)}(\mathbf{w}^\top \mathbf{x}^{(i)} + b)}{\|\mathbf{w}\|_2}
$$

由于 $(\mathbf{w}, b)$ 等比例缩放不改变超平面，可令所有样本中最小的函数间隔 $y^{(i)}(\mathbf{w}^\top \mathbf{x}^{(i)} + b) = 1$，则最大化最小几何间隔 $\frac{1}{\|\mathbf{w}\|_2}$ 等价于如下凸二次规划（QP）问题：

$$
\begin{aligned}
\min_{\mathbf{w}, b} \quad & \frac{1}{2} \|\mathbf{w}\|_2^2 \\
\text{s.t.} \quad & y^{(i)}(\mathbf{w}^\top \mathbf{x}^{(i)} + b) \ge 1, \quad i = 1, \dots, n
\end{aligned}
$$

### 2. 软间隔与 Hinge Loss 视角

真实数据往往线性不可分或存在噪声点。引入非负松弛变量 $\xi_i \ge 0$ 与惩罚参数 $C > 0$：

$$
\begin{aligned}
\min_{\mathbf{w}, b, \boldsymbol{\xi}} \quad & \frac{1}{2} \|\mathbf{w}\|_2^2 + C \sum_{i=1}^{n} \xi_i \\
\text{s.t.} \quad & y^{(i)}(\mathbf{w}^\top \mathbf{x}^{(i)} + b) \ge 1 - \xi_i, \quad \xi_i \ge 0
\end{aligned}
$$

由约束条件易见，最优 $\xi_i^* = \max\!\left(0,\; 1 - y^{(i)}(\mathbf{w}^\top \mathbf{x}^{(i)} + b)\right)$，因此软间隔 SVM 严格等价于带 $L_2$ 正则化的**合页损失（Hinge Loss）**最小化：

$$
\min_{\mathbf{w}, b} \frac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{i=1}^{n} \max\!\left(0,\; 1 - y^{(i)}(\mathbf{w}^\top \mathbf{x}^{(i)} + b)\right)
$$

### 3. 拉格朗日对偶与核技巧（Kernel Trick）

??? note "推导：软间隔 SVM 的拉格朗日对偶问题与 KKT 条件"
    为原始问题引入拉格朗日乘子 $\alpha_i \ge 0$ 与 $\mu_i \ge 0$：

    $$
    \mathcal{L}(\mathbf{w}, b, \boldsymbol{\xi}, \boldsymbol{\alpha}, \boldsymbol{\mu}) = \frac{1}{2}\|\mathbf{w}\|_2^2 + C\sum_{i=1}^{n} \xi_i - \sum_{i=1}^{n}\alpha_i \left[y^{(i)}(\mathbf{w}^\top \mathbf{x}^{(i)} + b) - 1 + \xi_i\right] - \sum_{i=1}^{n}\mu_i \xi_i
    $$

    分别对原始变量 $\mathbf{w}, b, \xi_i$ 求偏导令零：

    $$
    \mathbf{w} = \sum_{i=1}^{n} \alpha_i y^{(i)} \mathbf{x}^{(i)}, \qquad \sum_{i=1}^{n} \alpha_i y^{(i)} = 0, \qquad C - \alpha_i - \mu_i = 0 \implies 0 \le \alpha_i \le C
    $$

    代回 $\mathcal{L}$ 消去原始变量，得到标准对偶问题：

    $$
    \begin{aligned}
    \max_{\boldsymbol{\alpha}} \quad & \sum_{i=1}^{n} \alpha_i - \frac{1}{2} \sum_{i=1}^{n}\sum_{j=1}^{n} \alpha_i \alpha_j y^{(i)} y^{(j)} \langle \mathbf{x}^{(i)}, \mathbf{x}^{(j)} \rangle \\
    \text{s.t.} \quad & \sum_{i=1}^{n} \alpha_i y^{(i)} = 0, \qquad 0 \le \alpha_i \le C
    \end{aligned}
    $$

    由 KKT 互补松弛条件可知：
    - 若 $\alpha_i = 0$，样本在间隔外且被正确分类，对超平面**毫无影响**；
    - 若 $0 < \alpha_i < C$，则 $\xi_i = 0$ 且 $y^{(i)}(\mathbf{w}^\top \mathbf{x}^{(i)} + b) = 1$，样本严格位于**间隔边界**上（自由支持向量）；
    - 若 $\alpha_i = C$，样本位于间隔内部或被误分类。

观察对偶目标与预测函数 $f(\mathbf{x}) = \sum_{i} \alpha_i y^{(i)} \langle \mathbf{x}^{(i)}, \mathbf{x} \rangle + b$：样本只以内积形式出现！如果先做非线性特征映射 $\phi(\mathbf{x})$，只需定义一个满足 **Mercer 条件**（对应核矩阵半正定）的核函数 $K(\mathbf{x}, \mathbf{z}) = \langle \phi(\mathbf{x}), \phi(\mathbf{z}) \rangle$，就能在**不显式计算高维甚至无穷维坐标 $\phi(\mathbf{x})$** 的情况下完成高效内积运算。

| 核函数名称 | 表达式 $K(\mathbf{x}, \mathbf{z})$ | 特点与适用场景 |
| :--- | :--- | :--- |
| 线性核（Linear） | $\mathbf{x}^\top \mathbf{z}$ | 特征极高维且稀疏（如文本 TF-IDF） |
| 多项式核（Poly） | $(\gamma \mathbf{x}^\top \mathbf{z} + r)^p$ | 显式捕捉 $p$ 阶特征交叉，调参较敏感 |
| **高斯核（RBF）** | $\exp\!\left(-\gamma \|\mathbf{x} - \mathbf{z}\|_2^2\right)$ | 隐式映射到无穷维空间，默认非线性首选；$\gamma$ 越大决策边界越弯曲易过拟合 |

## 算法实现

=== "NumPy 次梯度求解线性 SVM（Hinge Loss）"

    ```python
    import numpy as np


    class LinearSVM:
        """通过次梯度下降求解原始问题 0.5*||w||^2 + C * sum(max(0, 1 - y*(w^T x + b)))"""

        def __init__(self, C: float = 1.0, lr: float = 1e-3, n_iters: int = 1000) -> None:
            self.C = C
            self.lr = lr
            self.n_iters = n_iters
            self.w: np.ndarray | None = None
            self.b: float = 0.0

        def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearSVM":
            # 确保标签为 {-1, +1}
            y_signed = np.where(y <= 0, -1.0, 1.0)
            n, d = X.shape
            self.w = np.zeros(d)
            self.b = 0.0

            for _ in range(self.n_iters):
                margins = y_signed * (X @ self.w + self.b)
                active = margins < 1.0
                grad_w = self.w - (self.C / n) * (X[active].T @ y_signed[active])
                grad_b = -(self.C / n) * float(np.sum(y_signed[active]))
                self.w -= self.lr * grad_w
                self.b -= self.lr * grad_b
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.where(X @ self.w + self.b >= 0, 1, 0)
    ```

=== "scikit-learn RBF 核 SVM 调参"

    ```python
    from sklearn.datasets import make_moons
    from sklearn.model_selection import GridSearchCV, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    X, y = make_moons(n_samples=600, noise=0.25, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    pipe = Pipeline([("scaler", StandardScaler()), ("svc", SVC(kernel="rbf"))])
    search = GridSearchCV(
        pipe,
        param_grid={"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.1, 1.0]},
        cv=5,
    )
    search.fit(X_tr, y_tr)
    print("Best params:", search.best_params_)
    print(f"Test accuracy: {search.score(X_te, y_te):.4f}")
    ```

## 优缺点与复杂度分析

- **训练复杂度**：核 SVM（基于 SMO 算法）约为 $\mathcal{O}(n^2 d)$ 至 $\mathcal{O}(n^3)$，存储核矩阵需 $\mathcal{O}(n^2)$ 内存；线性 SVM（`LinearSVC` 原始求解）可降至 $\mathcal{O}(nd)$。
- **优点**：在中小规模、高维连续空间中泛化极强；凸优化无局部极小值；稀疏支持向量表示节省推理计算。
- **缺点**：样本数超过数万时核 SVM 训练极慢；对特征尺度和 $(C, \gamma)$ 超参极为敏感；原生不输出校准概率。

## 常见坑点与扩展阅读

!!! warning "常见坑点"
    1. **不做标准化直接跑 RBF 核 SVM**：RBF 核依赖欧氏距离 $\|\mathbf{x}-\mathbf{z}\|_2^2$，量纲大的单个特征会直接主导核函数值，导致其他特征完全失效。
    2. **盲目开启 `SVC(probability=True)`**：开启后内部会额外跑 5 折交叉验证做 Platt Scaling，不仅慢 5 倍，且在极小数据集上概率预测可能与 `predict()` 决策边界略有不一致。
    3. **大规模线性场景误用 `SVC(kernel="linear")`**：`SVC` 基于 `libsvm` 对偶求解（复杂度近平方级），样本多时应改用基于 `liblinear` 的 `LinearSVC` 或 `SGDClassifier(loss="hinge")`。

- **扩展阅读**：李航《统计学习方法》第 7 章（支持向量机）；Corinna Cortes & Vladimir Vapnik, *Support-Vector Networks* (Machine Learning, 1995)。

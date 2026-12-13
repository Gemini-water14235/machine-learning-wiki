# 线性回归与正则化

## 概念与直观理解

**线性回归（Linear Regression）**是最基础的监督学习模型：它假设目标值 $y$ 可以表示为输入特征 $\mathbf{x} \in \mathbb{R}^d$ 的仿射组合加上随机噪声。通过最小化预测值与真实值之间的残差平方和，线性回归在特征空间中拟合出一个最佳超平面。

当特征维度较高、样本量偏少或存在**多重共线性（Multicollinearity）**时，普通最小二乘（OLS）的参数方差会急剧膨胀。引入**正则化（Regularization）**——对权重施加 $L_2$ 惩罚（岭回归 Ridge）或 $L_1$ 惩罚（Lasso）——是控制模型复杂度、实现偏差-方差权衡最经典的手段。

## 数学原理与推导

### 1. 普通最小二乘（OLS）与正规方程

将偏置项吸收进增广特征向量（即在设计矩阵 $\mathbf{X} \in \mathbb{R}^{n \times (d+1)}$ 左侧拼一列全 $1$），线性模型写为 $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$。最小二乘目标函数为：

$$
J(\mathbf{w}) = \frac{1}{2n} \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2 = \frac{1}{2n} (\mathbf{X}\mathbf{w} - \mathbf{y})^\top (\mathbf{X}\mathbf{w} - \mathbf{y})
$$

对 $\mathbf{w}$ 求梯度并令其为零：

$$
\nabla_{\mathbf{w}} J(\mathbf{w}) = \frac{1}{n} \mathbf{X}^\top (\mathbf{X}\mathbf{w} - \mathbf{y}) = \mathbf{0} \implies \mathbf{X}^\top \mathbf{X} \mathbf{w} = \mathbf{X}^\top \mathbf{y}
$$

当 $\mathbf{X}$ 列满秩（$\mathbf{X}^\top \mathbf{X}$ 可逆）时，存在唯一闭式解（**正规方程 Normal Equation**）：

$$
\hat{\mathbf{w}}_{\mathrm{OLS}} = (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{y}
$$

!!! info "几何解释：正交投影"
    预测向量 $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}_{\mathrm{OLS}} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y}$ 本质上是将观测向量 $\mathbf{y} \in \mathbb{R}^n$ **正交投影**到设计矩阵 $\mathbf{X}$ 的列空间 $\operatorname{Col}(\mathbf{X})$ 中。因此残差向量 $\mathbf{e} = \mathbf{y} - \hat{\mathbf{y}}$ 与 $\mathbf{X}$ 的每一列都正交（$\mathbf{X}^\top \mathbf{e} = \mathbf{0}$）。

### 2. Ridge 回归（$L_2$ 正则化）

在残差平方和后加入权重平方惩罚（注意：**通常不对偏置项 $b$ 做正则化**）：

$$
J_{\mathrm{Ridge}}(\mathbf{w}) = \frac{1}{2} \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2 + \frac{\lambda}{2} \|\mathbf{w}\|_2^2 \qquad (\lambda > 0)
$$

其闭式解为：

$$
\hat{\mathbf{w}}_{\mathrm{Ridge}} = (\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I})^{-1} \mathbf{X}^\top \mathbf{y}
$$

- **数值稳定性**：即使 $\mathbf{X}^\top \mathbf{X}$ 奇异或病态（如 $d > n$ 或特征高度共线），加上 $\lambda \mathbf{I}$ 后矩阵变为严格正定，条件数大幅下降，必然可逆；
- **收缩效应**：从 SVD 视角 $\mathbf{X} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$ 可知，岭回归将每个奇异方向 $\sigma_j$ 的投影系数乘以收缩因子 $\frac{\sigma_j^2}{\sigma_j^2 + \lambda} < 1$，对小奇异值（高方差噪声方向）压制尤为明显。

### 3. Lasso 回归（$L_1$ 正则化）与 ElasticNet

Lasso 在目标函数中引入 $L_1$ 范数惩罚：

$$
J_{\mathrm{Lasso}}(\mathbf{w}) = \frac{1}{2n} \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2 + \lambda \|\mathbf{w}\|_1
$$

- **稀疏解与自动特征选择**：按拉格朗日对偶视角，Lasso 等价于在约束区域 $\|\mathbf{w}\|_1 \le t$ 内最小化误差。二维空间中 $L_1$ 球是一个带尖角的菱形，误差椭圆等高线大概率首先切在坐标轴的顶点上，使得部分权重精确等于 $0$；而 $L_2$ 球是光滑圆形，切点通常不会落在坐标轴上，仅把权重均匀缩小。
- **求解方法**：因 $|w_j|$ 在 $0$ 处不可微，Lasso 无闭式解，工程中常采用**坐标下降法（Coordinate Descent）**与软阈值算子（Soft-Thresholding）或近端梯度下降（ISTA/FISTA）求解。
- **ElasticNet**：结合两者优势 $\lambda_1 \|\mathbf{w}\|_1 + \frac{\lambda_2}{2}\|\mathbf{w}\|_2^2$，在存在高度相关特征组时能避免 Lasso 随机只挑其中一个特征的脆弱性。

## 算法实现

=== "NumPy 手写（闭式解 + 坐标下降 Lasso）"

    ```python
    import numpy as np


    def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float = 1.0) -> tuple[np.ndarray, float]:
        """对特征中心化后求解岭回归（不惩罚偏置项）"""
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean
        d = Xc.shape[1]
        w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d), Xc.T @ yc)
        b = float(y_mean - x_mean @ w)
        return w, b


    def soft_threshold(rho: float, lam: float) -> float:
        if rho > lam:
            return rho - lam
        if rho < -lam:
            return rho + lam
        return 0.0


    def fit_lasso_cd(X: np.ndarray, y: np.ndarray, lam: float = 0.1, n_iters: int = 200) -> tuple[np.ndarray, float]:
        """坐标下降法求解 Lasso 回归"""
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean
        n, d = Xc.shape
        w = np.zeros(d)
        col_norm_sq = np.sum(Xc ** 2, axis=0) / n

        for _ in range(n_iters):
            for j in range(d):
                if col_norm_sq[j] == 0:
                    continue
                residual = yc - Xc @ w + Xc[:, j] * w[j]
                rho = float(Xc[:, j] @ residual) / n
                w[j] = soft_threshold(rho, lam) / col_norm_sq[j]

        b = float(y_mean - x_mean @ w)
        return w, b
    ```

=== "scikit-learn 工程调用"

    ```python
    from sklearn.datasets import make_regression
    from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = make_regression(n_samples=300, n_features=20, n_informative=5, noise=10.0, random_state=42)

    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0])).fit(X, y)
    lasso = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=42)).fit(X, y)
    enet = make_pipeline(StandardScaler(), ElasticNetCV(cv=5, l1_ratio=[0.1, 0.5, 0.9], random_state=42)).fit(X, y)

    print("Ridge R2:", ridge.score(X, y))
    print("Lasso non-zero features:", (lasso[-1].coef_ != 0).sum())
    print("ElasticNet R2:", enet.score(X, y))
    ```

## OLS、Ridge、Lasso 与 ElasticNet 对比

| 模型 | 惩罚项 | 闭式解 | 稀疏性（特征选择） | 高度共线特征表现 | 贝叶斯先验视角 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **OLS** | 无 | 有 | 无 | 方差剧增、系数不稳定 | 均匀先验（MLE） |
| **Ridge** | $\lambda \|\mathbf{w}\|_2^2$ | 有 | 无（权重趋近但不为 $0$） | 均摊相关特征权重，稳定性极佳 | 高斯先验（MAP） |
| **Lasso** | $\lambda \|\mathbf{w}\|_1$ | 无 | 强（精确置零） | 倾向于任选其一，其余置零 | 拉普拉斯先验（MAP） |
| **ElasticNet** | $\lambda_1\|\mathbf{w}\|_1 + \lambda_2\|\mathbf{w}\|_2^2$ | 无 | 中等（成组筛选） | 具备成组效应（Grouping Effect） | 高斯 + 拉普拉斯混合先验 |

## 常见坑点与扩展阅读

!!! warning "工程与面试常见坑点"
    1. **使用正则化前忘记特征标准化**：若特征 $x_1$ 单位是“毫米”（数值大、对应权重小），$x_2$ 单位是“公里”（数值小、对应权重大），不缩放直接施加 $\|\mathbf{w}\|_2^2$ 会不公平地重罚 $x_2$。
    2. **把偏置项 $b$ 一起正则化**：惩罚截距会导致模型预测结果依赖目标值 $y$ 的平移量，破坏平移不变性。
    3. **忽略异常值对 MSE 的破坏**：残差平方会极大放大离群点影响；若数据存在重尾噪声，应改用 **Huber Loss** 或 **MAE（$L_1$ 损失）**。

- **扩展阅读**：Trevor Hastie, Robert Tibshirani, Jerome Friedman, *The Elements of Statistical Learning (ESL)* 第 3 章。

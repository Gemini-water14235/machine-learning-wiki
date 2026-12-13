# 聚类与降维

## 概念与直观理解

在没有标签 $y$ 的**无监督学习（Unsupervised Learning）**中，我们希望自动挖掘数据的内在几何结构：

- **聚类（Clustering）**寻找样本的自然分组，使“簇内样本尽可能相似，簇间样本尽可能疏远”，最经典的是 **K-Means**；
- **降维（Dimensionality Reduction）**寻找高维数据的低维子空间或流形表示，用于去噪、压缩存储、消除多重共线性与二维/三维可视化，最经典的是 **主成分分析（PCA）**。

## 数学原理与推导

### 1. K-Means 聚类与 K-Means++ 初始化

给定样本集 $\{\mathbf{x}^{(1)}, \dots, \mathbf{x}^{(n)}\}$ 与簇数 $K$，K-Means 最小化**簇内平方和（WCSS / Inertia）**：

$$
J(\{C_k\}, \{\boldsymbol{\mu}_k\}) = \sum_{k=1}^{K} \sum_{\mathbf{x}^{(i)} \in C_k} \|\mathbf{x}^{(i)} - \boldsymbol{\mu}_k\|_2^2
$$

该目标是组合非凸问题（NP-hard），标准 **Lloyd 算法**采用交替坐标下降（可视为各向同性高斯混合模型 GMM 在方差 $\sigma^2 \to 0$ 时的硬分配 EM 特例）：

1. **分配步（E-step）**：固定质心 $\boldsymbol{\mu}_k$，将每个样本归入欧氏距离最近的簇 $c_i = \arg\min_k \|\mathbf{x}^{(i)} - \boldsymbol{\mu}_k\|_2^2$；
2. **更新步（M-step）**：固定簇划分，令 $\frac{\partial J}{\partial \boldsymbol{\mu}_k} = \mathbf{0}$，更新质心为簇内均值 $\boldsymbol{\mu}_k = \frac{1}{|C_k|} \sum_{\mathbf{x}^{(i)} \in C_k} \mathbf{x}^{(i)}$。

每一步均保证目标 $J$ 单调不增，有限步内必然收敛至局部极小值。为避免随机初始化陷入劣质局部解，**K-Means++** 按与“当前最近已有质心距离平方 $D(\mathbf{x})^2$”成正比的概率依次采样初始质心，可将期望目标控制在全局最优的 $\mathcal{O}(\log K)$ 倍以内。

### 2. 主成分分析（PCA）：双视角等价推导

设设计矩阵 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 已完成**零均值中心化**（每列减去均值），样本协方差矩阵为 $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top \mathbf{X} \in \mathbb{R}^{d \times d}$。我们希望寻找 $k$ 个两两正交的单位方向 $\mathbf{W} = [\mathbf{w}_1, \dots, \mathbf{w}_k] \in \mathbb{R}^{d \times k}$（$\mathbf{W}^\top \mathbf{W} = \mathbf{I}_k$），将样本投影为 $\mathbf{Z} = \mathbf{X}\mathbf{W} \in \mathbb{R}^{n \times k}$。

- **视角 A（最大投影方差）**：保留信息最多的方向，即投影后方差最大：

$$
\max_{\mathbf{W}^\top \mathbf{W} = \mathbf{I}_k} \operatorname{tr}(\mathbf{W}^\top \mathbf{S} \mathbf{W})
$$

- **视角 B（最小重构误差）**：用低维坐标重构原数据 $\hat{\mathbf{X}} = \mathbf{Z}\mathbf{W}^\top = \mathbf{X}\mathbf{W}\mathbf{W}^\top$，使重构均方误差最小：

$$
\min_{\mathbf{W}^\top \mathbf{W} = \mathbf{I}_k} \frac{1}{n}\|\mathbf{X} - \mathbf{X}\mathbf{W}\mathbf{W}^\top\|_F^2
$$

??? note "证明：最大方差视角与最小重构误差视角完全等价，且最优解为前 $k$ 个特征向量"
    展开重构误差（利用 $\|\mathbf{A}\|_F^2 = \operatorname{tr}(\mathbf{A}^\top \mathbf{A})$ 与 $\mathbf{W}^\top \mathbf{W} = \mathbf{I}_k$）：

    $$
    \begin{aligned}
    \frac{1}{n}\|\mathbf{X} - \mathbf{X}\mathbf{W}\mathbf{W}^\top\|_F^2
    &= \frac{1}{n}\operatorname{tr}(\mathbf{X}^\top \mathbf{X}) - \frac{2}{n}\operatorname{tr}(\mathbf{W}^\top \mathbf{X}^\top \mathbf{X} \mathbf{W}) + \frac{1}{n}\operatorname{tr}(\mathbf{W}\mathbf{W}^\top \mathbf{X}^\top \mathbf{X} \mathbf{W}\mathbf{W}^\top) \\
    &= \operatorname{tr}(\mathbf{S}) - \operatorname{tr}(\mathbf{W}^\top \mathbf{S} \mathbf{W})
    \end{aligned}
    $$

    因 $\operatorname{tr}(\mathbf{S})$ 为常数，最小化重构误差严格等价于最大化 $\operatorname{tr}(\mathbf{W}^\top \mathbf{S} \mathbf{W})$！

    对单主成分 $\max_{\|\mathbf{w}\|_2=1} \mathbf{w}^\top \mathbf{S} \mathbf{w}$ 构造拉格朗日函数 $\mathcal{L}(\mathbf{w}, \lambda) = \mathbf{w}^\top \mathbf{S}\mathbf{w} - \lambda(\mathbf{w}^\top \mathbf{w} - 1)$，求导令零得：

    $$
    \mathbf{S}\mathbf{w} = \lambda \mathbf{w}, \qquad \mathbf{w}^\top \mathbf{S}\mathbf{w} = \lambda
    $$

    因此最优 $\mathbf{w}_1$ 是协方差矩阵 $\mathbf{S}$ 最大特征值对应的特征向量；依此类推，前 $k$ 个主成分恰好是 $\mathbf{S}$ 的前 $k$ 大特征值 $\lambda_1 \ge \dots \ge \lambda_k$ 对应的标准正交特征向量，累计解释方差比为 $\frac{\sum_{j=1}^k \lambda_j}{\sum_{j=1}^d \lambda_j}$。

!!! tip "工程求解：SVD 而非显式计算协方差矩阵"
    直接对中心化矩阵 $\mathbf{X}$ 做奇异值分解 $\mathbf{X} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$，则 $\mathbf{V}$ 的前 $k$ 列就是主成分方向，特征值为 $\lambda_j = \sigma_j^2 / n$。这样无需显式构造 $d \times d$ 矩阵 $\mathbf{X}^\top \mathbf{X}$，既避免条件数平方导致的精度损失，也极大节省高维场景（$d \gg n$）的内存。

### 3. 非线性降维简介（t-SNE 与 UMAP）

PCA 只能捕捉全局线性结构。面对流形分布数据（如 MNIST 手写数字或词向量可视化）时，常用局部邻域保持方法：

- **t-SNE**：在高维用高斯核建模近邻相似度，在低维用重尾的学生 $t$-分布（自由度为 $1$）缓解“拥挤问题”，通过最小化 KL 散度保持局部簇结构；
- **UMAP**：基于黎曼几何与模糊拓扑图，计算速度通常远快于 t-SNE，且更好地兼顾局部簇与全局相对位置。

## 算法实现（NumPy SVD-PCA 与 K-Means++）

```python
import numpy as np


def pca_svd(X: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """基于 SVD 的 PCA 实现，返回降维结果、主成分方向与解释方差比"""
    X_centered = X - X.mean(axis=0, keepdims=True)
    _, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
    components = Vt[:n_components].T          # (d, k)
    Z = X_centered @ components               # (n, k)
    var_ratio = (s ** 2) / np.sum(s ** 2)
    return Z, components, var_ratio[:n_components]


def kmeans_pp(X: np.ndarray, k: int, max_iters: int = 100, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """K-Means++ 初始化 + Lloyd 迭代"""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    centroids = [X[rng.integers(n)]]
    for _ in range(1, k):
        dist_sq = np.min(
            np.sum((X[:, None, :] - np.array(centroids)[None, :, :]) ** 2, axis=-1),
            axis=1,
        )
        probs = dist_sq / np.sum(dist_sq)
        centroids.append(X[rng.choice(n, p=probs)])
    centers = np.array(centroids)

    for _ in range(max_iters):
        dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        labels = np.argmin(dists, axis=1)
        new_centers = np.array([
            X[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]
            for j in range(k)
        ])
        if np.allclose(centers, new_centers):
            break
        centers = new_centers
    return labels, centers
```

## 常见无监督方法对比

| 方法 | 类型 | 核心假设 | 优点 | 局限性 |
| :--- | :---: | :--- | :--- | :--- |
| **K-Means++** | 聚类 | 凸球状簇、簇方差相近 | 简单高效 $\mathcal{O}(nKdT)$ | 需预指定 $K$，对非球状簇和异常值敏感 |
| **DBSCAN** | 聚类 | 密度连通区域 | 可发现任意形状簇，自动识别噪声点 | 对密度不均数据和距离参数 $\epsilon$ 敏感 |
| **PCA** | 降维 | 全局线性子空间 | 有唯一解析解、可逆重构、新样本可直接投影 | 无法捕捉非线性流形，主成分物理可解释性弱 |
| **t-SNE / UMAP** | 降维 | 局部邻域流形 | 二维可视化聚类效果极佳 | t-SNE 簇间距与簇大小不可直接定量解读，计算较慢 |

## 常见坑点与扩展阅读

!!! warning "常见坑点"
    1. **PCA 前忘记中心化（或量纲未标准化）**：不减均值会使第一主成分指向数据均值方向而非最大方差方向；不同单位的特征必须先 `StandardScaler`，否则方差最大的单位会垄断第一主成分。
    2. **在全量数据上拟合 PCA 造成数据泄漏**：必须仅在训练集上 `pca.fit(X_train)`，再 `transform` 验证集与测试集。
    3. **过度解读 t-SNE 图形**：t-SNE 的全局距离、簇间空隙与簇面积并不严格反映真实高维距离，切勿仅凭 t-SNE 团块距离得出“类 A 比类 B 更接近类 C”的定量结论。

- **扩展阅读**：Laurens van der Maaten & Geoffrey Hinton, *Visualizing Data using t-SNE* (JMLR 2008)；David Arthur & Sergei Vassilvitskii, *k-means++: The Advantages of Careful Seeding* (SODA 2007)。

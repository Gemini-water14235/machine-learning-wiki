# 决策树与集成学习

## 概念与直观理解

**决策树（Decision Tree）**通过对特征空间递归地做轴平行切分（`if feature_j <= threshold`），构建一棵从根节点到叶节点的树状规则集。单棵深决策树表达能力极强，但方差极高——训练数据轻微扰动就可能长出完全不同的树结构。

**集成学习（Ensemble Learning）**通过组合多棵弱学习器打破“单树瓶颈”，形成两大核心范式：

- **Bagging（并行降方差）**：通过自助采样（Bootstrap）独立训练多棵高方差深树再投票/平均，代表算法为**随机森林（Random Forest）**；
- **Boosting（串行降偏差）**：每一轮训练一棵新树专门拟合前面所有树尚未拟合好的残差/负梯度，代表算法为 **GBDT**、**XGBoost** 与 **LightGBM**。

## 数学原理与推导

### 1. 决策树分裂准则（ID3 / C4.5 / CART）

记当前节点样本集合为 $D$，第 $k$ 类样本占比为 $p_k$：

- **信息熵（ID3）与信息增益比（C4.5）**：

$$
\operatorname{Ent}(D) = -\sum_{k=1}^{K} p_k \log_2 p_k, \qquad \operatorname{Gain}(D, a) = \operatorname{Ent}(D) - \sum_{v} \frac{|D^v|}{|D|} \operatorname{Ent}(D^v)
$$

  为缓解信息增益偏好高基数特征（如“学号/ID”）的缺陷，C4.5 改用增益率 $\operatorname{Gain\_ratio}(D, a) = \frac{\operatorname{Gain}(D, a)}{\operatorname{IV}(a)}$。

- **基尼不纯度（CART 分类树）**：随机抽两个样本类别不一致的概率：

$$
\operatorname{Gini}(D) = 1 - \sum_{k=1}^{K} p_k^2
$$

- **平方误差最小化（CART 回归树）**：寻找切分特征 $j$ 与切分点 $s$，将空间分为 $R_1, R_2$，最小化左右子区域内的方差之和：

$$
\min_{j, s} \left[ \sum_{\mathbf{x}^{(i)} \in R_1(j, s)} (y^{(i)} - \bar{y}_{R_1})^2 + \sum_{\mathbf{x}^{(i)} \in R_2(j, s)} (y^{(i)} - \bar{y}_{R_2})^2 \right]
$$

### 2. 随机森林（Bagging + 特征随机抽样）

若 $M$ 个同分布基学习器方差均为 $\sigma^2$、两两相关系数为 $\rho$，则集成平均预测的方差为：

$$
\operatorname{Var}\!\left(\frac{1}{M}\sum_{m=1}^{M} f_m(\mathbf{x})\right) = \rho \sigma^2 + \frac{1 - \rho}{M}\sigma^2
$$

随着树的数量 $M \to \infty$，第二项趋近 $0$，方差下界受限于树间相关性 $\rho$。随机森林在每次节点分裂时仅从 $d$ 个特征中随机抽取 $k$ 个（分类常取 $\sqrt{d}$，回归常取 $d/3$），目的正是**进一步降低 $\rho$**，从而显著压缩集成方差。

### 3. GBDT（梯度提升决策树）

GBDT 将加法模型 $\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + \eta f_t(\mathbf{x}_i)$ 的训练视为**函数空间中的梯度下降**：第 $t$ 棵回归树 $f_t$ 拟合的不是原始标签，而是损失函数关于当前预测值的**负梯度（伪残差）**：

$$
r_{i}^{(t)} = -\left[ \frac{\partial L(y_i, \hat{y}_i)}{\partial \hat{y}_i} \right]_{\hat{y}_i = \hat{y}_i^{(t-1)}}
$$

- 当损失为平方误差 $L = \frac{1}{2}(y - \hat{y})^2$ 时，负梯度恰好等于真实残差 $y_i - \hat{y}_i^{(t-1)}$；
- 当损失为二元交叉熵时，负梯度为 $y_i - \sigma(\hat{y}_i^{(t-1)})$，使得回归树可以直接解决分类与排序问题。

### 4. XGBoost 的二阶泰勒展开推导

XGBoost 在第 $t$ 轮显式加入树结构正则项 $\Omega(f_t) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2$（$T$ 为叶节点数，$w_j$ 为第 $j$ 个叶节点输出值），并对损失函数做**二阶泰勒展开**：

$$
\mathcal{L}^{(t)} \approx \sum_{i=1}^{n} \left[ L(y_i, \hat{y}_i^{(t-1)}) + g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t(\mathbf{x}_i)^2 \right] + \Omega(f_t)
$$

其中 $g_i = \partial_{\hat{y}^{(t-1)}} L(y_i, \hat{y}_i^{(t-1)})$，$h_i = \partial^2_{\hat{y}^{(t-1)}} L(y_i, \hat{y}_i^{(t-1)})$ 分别为一阶与二阶梯度。

??? note "推导：XGBoost 最优叶节点权重与分裂增益公式"
    记落入第 $j$ 个叶节点的样本索引集合为 $I_j$，令 $G_j = \sum_{i \in I_j} g_i$，$H_j = \sum_{i \in I_j} h_i$。去掉常数项，目标函数按叶节点分组为：

    $$
    \tilde{\mathcal{L}}^{(t)} = \sum_{j=1}^{T} \left[ G_j w_j + \frac{1}{2}(H_j + \lambda) w_j^2 \right] + \gamma T
    $$

    对每个独立二次项关于 $w_j$ 求导令零，立刻得到该树结构下的**最优叶节点权重**与**最小目标值**：

    $$
    w_j^* = -\frac{G_j}{H_j + \lambda}, \qquad \tilde{\mathcal{L}}^* = -\frac{1}{2} \sum_{j=1}^{T} \frac{G_j^2}{H_j + \lambda} + \gamma T
    $$

    因此将一个节点分裂为左子节点 $L$ 与右子节点 $R$ 带来的结构增益为：

    $$
    \mathcal{L}_{\mathrm{split}} = \frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma
    $$

    仅当 $\mathcal{L}_{\mathrm{split}} > 0$ 时才执行分裂（$\gamma$ 天然充当了预剪枝阈值）。

## 算法实现

=== "NumPy 极简 CART 回归树 + 梯度提升"

    ```python
    import numpy as np


    class StumpRegressor:
        """深度为 1 的回归决策树桩（演示 CART 分裂与 Boosting 基础）"""

        def __init__(self) -> None:
            self.feat: int = 0
            self.thresh: float = 0.0
            self.left_val: float = 0.0
            self.right_val: float = 0.0

        def fit(self, X: np.ndarray, y: np.ndarray) -> "StumpRegressor":
            best_loss = float("inf")
            _, d = X.shape
            for j in range(d):
                for t in np.unique(X[:, j]):
                    left = X[:, j] <= t
                    if not left.any() or left.all():
                        continue
                    yl, yr = y[left], y[~left]
                    loss = np.sum((yl - yl.mean()) ** 2) + np.sum((yr - yr.mean()) ** 2)
                    if loss < best_loss:
                        best_loss = loss
                        self.feat, self.thresh = j, float(t)
                        self.left_val, self.right_val = float(yl.mean()), float(yr.mean())
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.where(X[:, self.feat] <= self.thresh, self.left_val, self.right_val)


    def fit_simple_gbdt(X: np.ndarray, y: np.ndarray, n_estimators: int = 50, lr: float = 0.1):
        """使用 MSE 负梯度（残差）的极简 GBDT"""
        f0 = float(y.mean())
        pred = np.full_like(y, f0, dtype=float)
        trees = []
        for _ in range(n_estimators):
            residual = y - pred
            stump = StumpRegressor().fit(X, residual)
            pred += lr * stump.predict(X)
            trees.append(stump)
        return f0, trees
    ```

=== "scikit-learn 对比随机森林与 HistGradientBoosting"

    ```python
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score

    X, y = make_classification(n_samples=1500, n_features=20, n_informative=10, random_state=42)

    rf = RandomForestClassifier(n_estimators=200, max_features="sqrt", random_state=42, n_jobs=-1)
    hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)

    print(f"Random Forest AUC: {cross_val_score(rf, X, y, cv=5, scoring='roc_auc').mean():.4f}")
    print(f"HistGBDT AUC     : {cross_val_score(hgb, X, y, cv=5, scoring='roc_auc').mean():.4f}")
    ```

## Bagging 与主流 Boosting 框架对比

| 模型 | 集成方式 | 核心目标 | 分裂策略 / 工程优化 | 对异常值敏感度 |
| :--- | :---: | :---: | :--- | :---: |
| **随机森林** | Bagging（并行） | 降低方差 | 样本 Bootstrap + 特征子采样 | 低 |
| **传统 GBDT** | Boosting（串行） | 降低偏差 | 一阶负梯度拟合 | 中~高 |
| **XGBoost** | Boosting（串行） | 偏差 + 正则化 | 二阶泰勒展开、稀疏感知分裂、按层生长（Level-wise） | 中（支持 Huber/正则） |
| **LightGBM** | Boosting（串行） | 高速大规模 Boosting | 直方图分箱、GOSS、EFB、按叶生长（Leaf-wise） | 中（需控 `num_leaves`） |

## 常见坑点与扩展阅读

!!! warning "常见坑点"
    1. **误以为树模型需要特征标准化**：单调变换（如标准化、对数缩放）不改变特征排序，因此对决策树分裂点几乎无影响；但 One-Hot 处理超高基数类别特征会严重稀释分裂效率（此时优先用目标编码或 LightGBM/CatBoost 原生类别支持）。
    2. **树模型无法外推（Extrapolation）**：回归树叶节点输出是训练样本均值，面对超出训练集范围的时间趋势数据时，预测值会被截断为常数。
    3. **LightGBM Leaf-wise 过拟合**：按叶生长在中小数据集上容易长出极深偏斜子树，务必配合 `max_depth`、`num_leaves`（建议 $< 2^{\text{max\_depth}}$）与 `min_child_samples` 联合限制。

- **扩展阅读**：Tianqi Chen & Carlos Guestrin, *XGBoost: A Scalable Tree Boosting System* (KDD 2016)；Guolin Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree* (NeurIPS 2017)。

!!! tip "进阶架构子词条"
    想深入直方图做差加速、XGBoost 二阶曲率加权分位数草图、LightGBM GOSS/EFB 数学推导、CatBoost 有序目标编码（Ordered TS）与对称树位运算推理？请继续阅读：[GBDT 工业架构深度拆解（XGBoost / LightGBM / CatBoost）](gbdt-architectures.md)。

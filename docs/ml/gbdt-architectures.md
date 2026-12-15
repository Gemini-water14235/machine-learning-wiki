# GBDT 工业架构深度拆解（XGBoost / LightGBM / CatBoost）

> 本文承接 [决策树与集成学习基础](tree-ensemble.md) 的一阶/二阶提升理论，深入剖析三大工业级 GBDT 引擎在**分裂加速算法、大规模内存布局、样本与特征压缩、无泄漏类别编码以及树结构推理**上的底层架构差异。

## 演进动机与瓶颈量化

标准 GBDT（及 XGBoost 早期 `exact` 精确贪心分裂算法）对节点内每个特征执行全量排序与扫描。设样本数为 $n$、特征维数为 $d$、树深为 $D$：

- **预排序（Pre-Sorted）瓶颈**：即使提前对所有特征预排序，每层分裂仍需遍历 $n$ 个样本的间接索引并随机访问梯度数组 `(g_i, h_i)`，单棵树构建时间复杂度为 $\mathcal{O}(D \cdot n \cdot d)$，且需额外保存 `n x d` 个 32 位样本索引（$4nd$ 字节）。
- **缓存命中率灾难（Cache Miss）**：当 $n = 10^7, d = 500$ 时，梯度数组体积约 $80\text{ MB}$ 以上（远超 CPU L2/L3 Cache），按特征排序后的样本索引顺序是高度随机的，导致大量跨缓存行的随机访存，使训练彻底陷入 **Memory-Bound** 瓶颈。
- **类别特征的目标泄漏（Prediction Shift）**：面对高基数类别特征，朴素目标编码（Target Statistics）直接利用当前样本自身标签 $y_i$ 构造特征，在 Boosting 迭代中诱发严重的条件分布偏移，导致训练集与测试集表现割裂。

## 架构数据流与复杂度核算

三大引擎围绕“如何打破 $\mathcal{O}(nd)$ 扫描墙与消除类别泄漏”演化出截然不同的系统架构：

```mermaid
flowchart TB
    subgraph PreSort["传统预排序分裂 (XGBoost Exact)"]
        P1["预排序索引表<br/>(n x d int32)"] --> P2["随机间接寻址读取<br/>(g_i, h_i) 缓存失效"]
        P2 --> P3["扫描 O(n) 个候选切分点"]
    end

    subgraph Hist["直方图做差加速 (LightGBM / XGBoost Hist)"]
        H1["连续特征分箱<br/>(n x d uint8, B=256)"] --> H2["顺序访存累加小子节点直方图<br/>O(n_small x d)"]
        H2 --> H3["直方图做差<br/>H_large = H_parent - H_small<br/>仅需 O(B x d)"]
        H3 --> H4["扫描 O(B) 个桶边界找最优增益"]
    end

    subgraph Cat["对称树与有序编码 (CatBoost)"]
        C1["多组随机排列 sigma<br/>在线计算 Ordered TS"] --> C2["每层所有节点共享<br/>同一 (特征, 阈值)"]
        C2 --> C3["深度 D 对称树 -> 2^D 叶子表<br/>O(D) 位运算无分支推理"]
    end
```

### 复杂度与显存/内存定量核算

设分箱数 $B = 256$（单特征仅需 `uint8` 1 字节），叶子数为 $L$，树深为 $D$：

| 维度 | 预排序精确贪心（XGBoost Exact） | 直方图算法（LightGBM / XGBoost Hist） | 对称树（CatBoost Oblivious） |
| :--- | :--- | :--- | :--- |
| **特征矩阵内存** | $4nd$（值）$+ 4nd$（索引）$= 8nd$ Bytes | $1 \cdot nd$ Bytes（压缩 $8\times$） | $1 \cdot nd$ Bytes（分箱后） |
| **单次分裂直方图构建** | $\mathcal{O}(n_{\mathrm{node}} \cdot d)$（随机访存） | $\mathcal{O}(\min(n_L, n_R) \cdot d) + \mathcal{O}(Bd)$ | 每层整批遍历 $\mathcal{O}(n \cdot d)$ |
| **切分点扫描复杂度** | $\mathcal{O}(n_{\mathrm{node}} \cdot d)$ | $\mathcal{O}(B \cdot d)$（常量级 $B=256$） | $\mathcal{O}(B \cdot d)$（同层共享分裂） |
| **单样本推理访存** | 路径指针跳转 $\mathcal{O}(D)$（易分支预测失败） | 路径指针跳转 $\mathcal{O}(D)$ | 连续位掩码查表 $\mathcal{O}(D)$（SIMD 极快） |

## 关键数学机制推导

### 1. XGBoost：二阶曲率加权分位数草图与稀疏感知

为什么大规模近似分箱不能按样本个数等频切分，而必须用**二阶导数 $h_i$ 作为样本权重**？

??? note "推导：二阶泰勒目标的加权最小二乘配方与 Weighted Quantile Sketch"
    回顾第 $t$ 轮 XGBoost 的二阶展开目标（略去常数项与正则项）：

    $$
    \tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^{n} \left[ g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t(\mathbf{x}_i)^2 \right]
    $$

    对每一项按 $f_t(\mathbf{x}_i)$ 配方：

    $$
    \tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^{n} \frac{1}{2} h_i \left( f_t(\mathbf{x}_i) - \left(-\frac{g_i}{h_i}\right) \right)^2 + \underbrace{\text{const}}_{\text{与 } f_t \text{ 无关}}
    $$

    由此可见，第 $t$ 轮回归树本质上是在拟合以 $-g_i / h_i$ 为伪标签、以**二阶导 $h_i$ 为样本权重**的加权平方误差！例如逻辑回归中 $h_i = \hat{p}_i(1 - \hat{p}_i)$：预测极度确定的样本 $h_i \approx 0$ 对目标函数几乎无影响，而位于决策边界附近（$\hat{p}_i \approx 0.5$）的样本 $h_i$ 最大。

    因此 XGBoost 对特征 $k$ 定义**加权秩函数（Weighted Rank Function）**：

    $$
    r_k(z) = \frac{1}{\sum_{(x, h) \in \mathcal{D}_k} h} \sum_{(x, h) \in \mathcal{D}_k,\; x < z} h
    $$

    构造候选切分点集 $\{s_{k,1}, \dots, s_{k,l}\}$ 使得相邻点间加权秩差 $|r_k(s_{k,j}) - r_k(s_{k,j+1})| < \epsilon$，将有限的分桶名额集中投向曲率大、难分类的样本区域。

    此外，对于缺失值或稀疏零值，**稀疏感知分裂（Sparsity-Aware Split Finding）**仅遍历非缺失样本计算左右统计量，随后将所有缺失样本整体分别归入左枝与右枝各计算一次增益，取增益更大者作为该节点的**默认分支方向（Default Direction）**，在高度稀疏特征下复杂度线性于非零元数量 $\operatorname{nnz}(\mathbf{X})$。

### 2. LightGBM：GOSS 单边梯度采样与 EFB 互斥特征捆绑

LightGBM 在直方图做差与按叶生长（Leaf-wise）之外，从样本数 $n$ 和特征数 $d$ 两个维度同时降维：

- **GOSS（Gradient-based One-Side Sampling）**：梯度绝对值 $|g_i|$ 小的样本说明已拟合良好；若直接丢弃小梯度样本会扭曲数据分布。GOSS 按 $|g_i|$ 降序保留前 $a \times 100\%$ 的大梯度样本集合 $A$，再从剩余 $(1-a)$ 样本中随机抽取 $b \times 100\%$ 构成集合 $B$，并在计算信息增益时将 $B$ 中样本的梯度乘以放大系数 $\frac{1-a}{b}$。

??? note "推导：GOSS 近似方差增益的无偏性与误差界"
    对特征 $j$ 在切分点 $d$ 处的分裂，忽略常数与正则，定义精确方差增益（均方误差视角）：

    $$
    V_j(d) = \frac{1}{n}\left( \frac{\left(\sum_{x_i \in O_l} g_i\right)^2}{n_l} + \frac{\left(\sum_{x_i \in O_r} g_i\right)^2}{n_r} \right)
    $$

    GOSS 使用 $A$ 与重加权后的 $B$ 构造近似增益：

    $$
    \tilde{V}_j(d) = \frac{1}{n} \left( \frac{\left(\sum_{x_i \in A_l} g_i + \frac{1-a}{b}\sum_{x_i \in B_l} g_i\right)^2}{n_l} + \frac{\left(\sum_{x_i \in A_r} g_i + \frac{1-a}{b}\sum_{x_i \in B_r} g_i\right)^2}{n_r} \right)
    $$

    设小梯度剩余集合为 $A^c$（大小为 $(1-a)n$），对任意落在左子节点的 $x_i \in A^c_l$，其被选入 $B_l$ 的概率为 $\frac{b}{1-a}$。因此：

    $$
    \mathbb{E}_{B}\!\left[ \frac{1-a}{b} \sum_{x_i \in B_l} g_i \right] = \frac{1-a}{b} \sum_{x_i \in A^c_l} \frac{b}{1-a} g_i = \sum_{x_i \in A^c_l} g_i
    $$

    分子梯度和严格无偏！LightGBM 论文进一步证明近似误差满足 $|\tilde{V}_j(d) - V_j(d)| \le \mathcal{O}\!\left(\frac{1}{\sqrt{n}}\right)$，在海量样本下渐近收敛于精确增益，同时将样本计算量压缩至 $(a + b)n$。

- **EFB（Exclusive Feature Bundling）**：高维稀疏表格（如 One-Hot 特征）中许多特征几乎从不同时取非零值。将特征视为图顶点、冲突次数超过阈值的特征间连边，通过贪心图着色将互斥特征合并为一个特征束（Bundle），并为束内第 $k$ 个特征加上前缀桶偏移量 $\text{offset}_k = \sum_{m < k} B_m$，从而在不混淆取值的前提下将特征数 $d$ 压缩至 $d_{\mathrm{bundle}} \ll d$。

### 3. CatBoost：Prediction Shift 消除与对称树架构

传统 GBDT 在迭代过程中反复使用同一批训练集计算梯度并拟合新树，再对同一批样本更新残差，导致残差估计与真实测试分布之间产生**预测偏移（Prediction Shift）**；若直接对高基数类别特征使用全量目标统计（Greedy TS），样本自身的标签 $y_i$ 会直接渗入特征值中引发严重目标泄漏。

??? note "推导：CatBoost Ordered Target Statistics 与 Ordered Boosting"
    1. **Ordered TS（有序目标编码）**：对训练集引入随机排列 $\sigma = (\sigma_1, \dots, \sigma_n)$，样本 $\sigma_k$ 的类别编码**仅允许使用排在它之前的历史样本** $\{ \sigma_1, \dots, \sigma_{k-1} \}$ 计算平滑均值：

    $$
    \hat{x}_{\sigma_k}^{j} = \frac{\sum_{m=1}^{k-1} \mathbb{I}\!\left[ x_{\sigma_m}^{j} = x_{\sigma_k}^{j} \right] \cdot y_{\sigma_m} + a \cdot p}{\sum_{m=1}^{k-1} \mathbb{I}\!\left[ x_{\sigma_m}^{j} = x_{\sigma_k}^{j} \right] + a}
    $$

    其中 $p$ 为先验（如全局标签均值），$a > 0$ 为平滑强度。该构造严格保证了编码统计量与当前样本标签 $y_{\sigma_k}$ 条件独立，彻底阻断目标泄漏；为避免排在前面的样本方差过大，CatBoost 在不同树迭代中轮换多条随机排列。

    2. **Ordered Boosting**：同理，第 $t$ 轮计算样本 $\sigma_k$ 的残差梯度时，所使用的前置模型 $M_{k-1}$ 仅在 $\{\sigma_1, \dots, \sigma_{k-1}\}$ 上训练（工程上按对数尺度维护 $\lceil \log_2 n \rceil$ 个支持模型 $M_1, M_2, M_4, \dots$，将时间开销压至常数倍）。

    3. **对称树（Oblivious Decision Trees）**：深度为 $D$ 的树在同一层的所有 $2^d$ 个节点强制使用完全相同的 `(特征 j_d, 阈值 t_d)`。对任意输入 $\mathbf{x}$，只需计算 $D$ 个布尔比较位 $b_d = \mathbb{I}[x_{j_d} > t_d]$ 并拼成 $D$ 位无符号整数索引 $\text{idx} = \sum_{d=0}^{D-1} b_d 2^d \in [0, 2^D - 1]$，直接 $O(1)$ 查表读取叶节点权重。这种结构天然充当强结构正则化，且完全无条件分支跳转，推理吞吐远超非对称树。

## 底层算子级 NumPy 实现

下面不借助第三方树库，手写三大架构最核心的三个底层算子：**直方图做差分裂器**、**CatBoost 有序目标编码**与**对称树位运算推理引擎**：

```python
import numpy as np


class HistogramSplitter:
    """LightGBM/XGBoost-Hist 核心算子：量化分箱 + 父减左直方图做差加速"""

    def __init__(self, n_bins: int = 32, reg_lambda: float = 1.0, gamma: float = 0.0) -> None:
        self.n_bins = n_bins
        self.reg_lambda = reg_lambda
        self.gamma = gamma

    def build_histogram(
        self, X_binned: np.ndarray, g: np.ndarray, h: np.ndarray, indices: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """顺序累加指定样本子集的梯度与二阶导直方图，形状均为 (d, n_bins)"""
        n_features = X_binned.shape[1]
        G_hist = np.zeros((n_features, self.n_bins), dtype=np.float64)
        H_hist = np.zeros((n_features, self.n_bins), dtype=np.float64)
        sub_X = X_binned[indices]
        sub_g, sub_h = g[indices], h[indices]
        for j in range(n_features):
            np.add.at(G_hist[j], sub_X[:, j], sub_g)
            np.add.at(H_hist[j], sub_X[:, j], sub_h)
        return G_hist, H_hist

    @staticmethod
    def subtract_histogram(
        parent_GH: tuple[np.ndarray, np.ndarray], small_GH: tuple[np.ndarray, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """O(d * n_bins) 直方图做差：无需扫描大子节点样本"""
        return parent_GH[0] - small_GH[0], parent_GH[1] - small_GH[1]

    def find_best_split(self, G_hist: np.ndarray, H_hist: np.ndarray) -> tuple[int, int, float]:
        """在 O(d * n_bins) 内扫描所有桶边界寻找最大二阶分裂增益"""
        G_cum = np.cumsum(G_hist, axis=1)[:, :-1]
        H_cum = np.cumsum(H_hist, axis=1)[:, :-1]
        G_tot = G_hist.sum(axis=1, keepdims=True)
        H_tot = H_hist.sum(axis=1, keepdims=True)
        G_r, H_r = G_tot - G_cum, H_tot - H_cum

        lam = self.reg_lambda
        gain = 0.5 * (
            (G_cum ** 2) / (H_cum + lam)
            + (G_r ** 2) / (H_r + lam)
            - (G_tot ** 2) / (H_tot + lam)
        ) - self.gamma

        best_idx = int(np.argmax(gain))
        feat, bin_thresh = divmod(best_idx, self.n_bins - 1)
        return feat, bin_thresh, float(gain[feat, bin_thresh])


def ordered_target_encoding(
    cat_col: np.ndarray, y: np.ndarray, prior_weight: float = 10.0, seed: int = 42
) -> np.ndarray:
    """CatBoost Ordered Target Statistics：单条随机排列下零目标泄漏在线编码"""
    rng = np.random.default_rng(seed)
    n = len(cat_col)
    perm = rng.permutation(n)
    global_prior = float(np.mean(y))

    encoded = np.empty(n, dtype=np.float64)
    sum_by_cat: dict[int, float] = {}
    cnt_by_cat: dict[int, int] = {}

    for idx in perm:
        c = int(cat_col[idx])
        s = sum_by_cat.get(c, 0.0)
        k = cnt_by_cat.get(c, 0)
        # 严格只使用排在当前样本之前的历史样本统计量
        encoded[idx] = (s + prior_weight * global_prior) / (k + prior_weight)
        sum_by_cat[c] = s + float(y[idx])
        cnt_by_cat[c] = k + 1
    return encoded


class ObliviousTree:
    """CatBoost 对称树：O(D) 位运算无分支批量推理"""

    def __init__(self, features: list[int], thresholds: list[float], leaf_values: np.ndarray) -> None:
        assert len(features) == len(thresholds)
        assert len(leaf_values) == (1 << len(features))
        self.features = features
        self.thresholds = thresholds
        self.leaf_values = leaf_values

    def predict(self, X: np.ndarray) -> np.ndarray:
        leaf_idx = np.zeros(X.shape[0], dtype=np.int64)
        for depth, (feat, thresh) in enumerate(zip(self.features, self.thresholds)):
            leaf_idx |= (X[:, feat] > thresh).astype(np.int64) << depth
        return self.leaf_values[leaf_idx]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X_bin = rng.integers(0, 32, size=(1000, 8))
    g, h = rng.standard_normal(1000), np.ones(1000)

    splitter = HistogramSplitter(n_bins=32)
    parent = splitter.build_histogram(X_bin, g, h, np.arange(1000))
    left = splitter.build_histogram(X_bin, g, h, np.arange(300))
    right_fast = splitter.subtract_histogram(parent, left)
    right_ref = splitter.build_histogram(X_bin, g, h, np.arange(300, 1000))
    assert np.allclose(right_fast[0], right_ref[0]) and np.allclose(right_fast[1], right_ref[1])

    feat, bin_t, gain = splitter.find_best_split(*parent)
    print(f"Best split -> feat={feat}, bin<={bin_t}, gain={gain:.4f}")

    otree = ObliviousTree([0, 2, 5], [15.0, 10.0, 20.0], np.linspace(-1.0, 1.0, 8))
    print("ObliviousTree sample preds:", otree.predict(X_bin[:5].astype(float)))
```

## 三大工业架构全景对比

| 对比维度 | XGBoost（`hist` 模式） | LightGBM | CatBoost |
| :--- | :--- | :--- | :--- |
| **树生长策略** | 默认按层（Level-wise），可选 `lossguide` | 默认按叶（Leaf-wise），单步降损最快 | 对称树（Oblivious / Depth-wise 同层共享分裂） |
| **特征分箱与稀疏处理** | 二阶加权分位数草图 + 稀疏感知默认方向 | 直方图做差 + EFB 互斥特征捆绑 | 数值分箱 + 自动组合高阶类别交叉 |
| **样本采样加速** | 均匀/梯度子采样 | GOSS 单边梯度采样 | 贝叶斯/MVS（最小方差采样） |
| **原生类别特征支持** | 实验性最优划分（Fisher 排序） | 基于 $\frac{\sum g_i}{\sum h_i + \lambda}$ 排序划分 | **Ordered Target Statistics（工业最强防泄漏）** |
| **推理延迟特性** | 中（非对称树分支跳转） | 中（偏斜深树路径不均） | **极低（$2^D$ 查表无分支 SIMD）** |

## 工业训练失效模式与调优对策

!!! warning "典型失效模式与排查清单"
    1. **LightGBM 在中小数据集（$n < 10^4$）上严重过拟合**：Leaf-wise 倾向沿单条分支无限下钻，必须同时约束 `max_depth`、`num_leaves`（经验值 $\le 0.7 \times 2^{\text{max\_depth}}$）、`min_child_samples` 与 `min_gain_to_split`。
    2. **盲目开启 GOSS 导致回归/重尾噪声发散**：GOSS 放大了小梯度样本方差且与标准子采样（Bagging）互斥；在样本量低于数十万或噪声很大时，直接用 `hist` + `subsample` 往往更稳。
    3. **CatBoost 深对称树内存/欠拟合权衡**：对称树节点数随深度指数增长（$2^D$），深度超过 $10$ 时每棵树叶数达 $1024$ 以上极慢；通常保持 `depth` 在 `6~8` 并配合较高迭代轮数与早停。
    4. **XGBoost/LightGBM 处理超高基数 ID 特征直接喂整数**：树模型会对整数 ID 做大小切分制造伪顺序，或开启原生类别切分时在稀疏 ID 上严重过拟合，务必先过滤低频长尾（如 `min_freq` 合并为 `"__RARE__"`）并控制 `cat_smooth` / `max_cat_to_onehot`。

- **扩展阅读**：Tianqi Chen & Carlos Guestrin, *XGBoost* (KDD 2016)；Guolin Ke et al., *LightGBM* (NeurIPS 2017)；Liudmila Prokhorenkova et al., *CatBoost: unbiased boosting with categorical features* (NeurIPS 2018)。

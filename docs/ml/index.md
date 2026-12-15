# 经典机器学习

经典机器学习（统计学习）以清晰的假设空间与强可解释性著称。在结构化表格数据、中小规模样本集以及低延迟推理场景下，线性模型、支持向量机与梯度提升树（GBDT/XGBoost）依然具有极强的竞争力。

## 模块目录

<div class="grid cards" markdown>

-   **线性回归与正则化**

    ---

    最小二乘闭式解、几何投影解释，以及 Ridge ($L_2$) 与 Lasso ($L_1$) 正则化的对比分析。

    [:octicons-arrow-right-24: 阅读全文](linear-regression.md)

-   **逻辑回归与 Softmax**

    ---

    对数几率模型、Sigmoid 与 Softmax 概率映射、交叉熵梯度推导与多分类扩展。

    [:octicons-arrow-right-24: 阅读全文](logistic-regression.md)

-   **决策树与集成学习基础**

    ---

    CART 树分裂准则与剪枝、Bagging/随机森林，以及 GBDT 与 XGBoost 的二阶泰勒展开推导。

    [:octicons-arrow-right-24: 阅读全文](tree-ensemble.md)

-   **GBDT 工业架构深度拆解（进阶）**

    ---

    深入 XGBoost 二阶加权分位数、LightGBM 直方图做差/GOSS/EFB、CatBoost 有序目标编码与对称树位运算推理。

    [:octicons-arrow-right-24: 架构深潜](gbdt-architectures.md)

-   **支持向量机（SVM）**

    ---

    最大几何间隔、拉格朗日对偶、核技巧（RBF/多项式）与软间隔 Hinge Loss 视角。

    [:octicons-arrow-right-24: 阅读全文](svm.md)

-   **聚类与降维**

    ---

    K-Means 与 K-Means++、PCA（最大方差与最小重构误差双视角推导）及非线性降维简介。

    [:octicons-arrow-right-24: 阅读全文](unsupervised.md)

</div>

## 经典模型选型速查

| 算法族 | 任务类型 | 对特征缩放敏感？ | 擅长处理非线性？ | 典型优势场景 |
| :--- | :--- | :---: | :---: | :--- |
| 线性 / 逻辑回归 | 回归 / 分类 | 是 | 需手工特征交叉 | 高维稀疏特征（如 CTR 预估基线）、强可解释性需求 |
| 随机森林 / GBDT / XGBoost | 回归 / 分类 | 否 | 极强 | 结构化表格数据、含缺失值与异构特征的业务建模 |
| 核 SVM（RBF） | 分类 / 回归 | 极敏感 | 强 | 中小样本（$n \lesssim 5\times 10^4$）、高维连续特征 |
| K-Means / PCA | 聚类 / 降维 | 极敏感 | 否（线性/球状） | 探索性数据分析、数据压缩、去噪与可视化预处理 |

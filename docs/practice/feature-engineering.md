# 特征工程指南

## 概念与直观理解

> *"Applied machine learning is basically feature engineering."* —— Andrew Ng

在表格数据与工业业务场景中，模型架构只是引擎，**特征工程（Feature Engineering）**决定了燃料的质量：它通过清洗噪声、消除量纲失衡、编码离散类别以及构造贴合领域逻辑的交互特征，把原始业务字段转化为模型更容易消化和线性分离的数学表示。

## 核心技术体系

### 1. 缺失值与异常值处理

- **缺失值（Missing Values）**：
  - 首先判断缺失机制：如果是“未填写收入”这类**携带业务信息的缺失（MNAR）**，务必先增加一个布尔指示特征 `col_is_missing`（0/1），再填补原列；
  - 数值型常用中位数（抗异常值）或分组均值填补；类别型可直接赋予独立类别 `"__MISSING__"`；
  - 现代梯度提升树（LightGBM / XGBoost / HistGBDT）原生支持学习缺失值的最优默认分支方向，通常无需强行填补。
- **异常值（Outliers）**：
  - 区分“脏数据错误”（如年龄 `-5` 或 `999`）与“真实长尾极值”（如高净值大客户）；
  - 对长尾数值，可采用 **Winsorization（分位数截断，如截断至 1%~99%）** 或对数变换 $\log(1 + x)$ 压缩动态范围。

### 2. 数值特征缩放与分布变换

| 变换方式 | 数学公式 | 适用场景与特点 |
| :--- | :--- | :--- |
| **标准化（StandardScaler）** | $x' = \frac{x - \mu}{\sigma}$ | 线性/逻辑回归、SVM、PCA、神经网络默认首选 |
| **最小-最大归一化（MinMaxScaler）** | $x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$ | 需将值域严格限定在 $[0, 1]$，但极易受单个异常值压缩 |
| **鲁棒缩放（RobustScaler）** | $x' = \frac{x - Q_{50}}{Q_{75} - Q_{25}}$ | 含明显异常值时用中位数与四分位距（IQR）替代均值与标准差 |
| **对数 / Box-Cox / Yeo-Johnson** | $\log(1 + x)$ 等幂变换 | 消除重右偏分布（如金额、点击量、停留时长） |

### 3. 类别特征编码策略

| 编码方法 | 原理 | 适用基数与模型 | 注意事项 |
| :--- | :--- | :--- | :--- |
| **独热编码（One-Hot）** | 为每个取值生成一列 0/1 指示特征 | 低基数（$\lesssim 15$）+ 线性模型/MLP | 线性回归无正则时需 `drop="first"` 防共线性；高基数会导致维度爆炸 |
| **序数编码（Ordinal）** | 映射为有序整数 $0, 1, 2, \dots$ | 天然有序类别（如“低/中/高”）或树模型 | 不可对无序类别直接喂给线性模型，会引入虚假大小关系 |
| **频次编码（Frequency）** | 用类别在训练集中的出现频率替换 | 高基数类别 + 树模型 | 简单无泄漏，反映热门/长尾程度 |
| **目标编码（Target Encoding）** | 用该类别在训练集中的平滑目标均值替换 | 高基数（如城市、商户 ID、邮政编码） | **极易过拟合泄漏**！必须配合折外（Out-of-Fold）计算与贝叶斯平滑 |

!!! info "平滑目标编码公式（Smoothed Target Encoding）"
    为避免仅出现 1~2 次的稀有类别产生极端目标均值，引入先验权重 $m$ 向全局均值 $\bar{y}_{\mathrm{global}}$ 收缩：

    $$
    \hat{e}_c = \frac{n_c \cdot \bar{y}_c + m \cdot \bar{y}_{\mathrm{global}}}{n_c + m}
    $$

    其中 $n_c$ 为类别 $c$ 在当前训练折中的样本数，$\bar{y}_c$ 为其组内标签均值。

### 4. 特征构造与特征选择

- **高价值特征构造范式**：
  - **比率与差值**：点击率 `clicks / impressions`、客单价 `amount / orders`、当前值相对历史均值的偏离比例；
  - **分组聚合统计**：按用户/商品 ID 分组计算过去 7 天/30 天的均值、标准差、最大值、频次（**严格按时间戳窗口统计，严防未来穿越**）；
  - **周期时间编码**：将小时 $h \in [0, 23]$ 或星期映射为 $(\sin \frac{2\pi h}{24}, \cos \frac{2\pi h}{24})$，使 23 点与 0 点在空间中相邻。
- **特征选择三大方法**：
  - **过滤式（Filter）**：方差阈值、皮尔逊/斯皮尔曼相关系数、互信息（速度快，但忽略特征间协同效应）；
  - **包裹式（Wrapper）**：递归特征消除（RFE）、前向/后向逐步筛选（精度高但计算昂贵）；
  - **嵌入式（Embedded）**：Lasso $L_1$ 稀疏系数、树模型排列重要性（**Permutation Importance**，比默认分裂次数更可靠，不会偏袒高基数连续特征）与 **SHAP 值**。

## 代码示例（生产级 `ColumnTransformer` + `Pipeline` 零泄漏模板）

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 构造含缺失值、数值列与类别列的模拟表格数据
rng = np.random.default_rng(42)
n = 500
df = pd.DataFrame({
    "age": rng.integers(18, 65, size=n).astype(float),
    "income": rng.lognormal(mean=10, sigma=0.8, size=n),
    "city": rng.choice(["Beijing", "Shanghai", "Shenzhen", "Other"], size=n),
})
df.loc[rng.choice(n, size=30, replace=False), "age"] = np.nan
y = ((df["income"] > np.median(df["income"])) & (df["city"] != "Other")).astype(int)

num_cols = ["age", "income"]
cat_cols = ["city"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]),
            num_cols,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                ("ohe", OneHotEncoder(handle_unknown="ignore")),
            ]),
            cat_cols,
        ),
    ]
)

model = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(max_iter=1000)),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, df, y, cv=cv, scoring="roc_auc")
print(f"5-Fold CV ROC-AUC: {scores.mean():.4f} +/- {scores.std():.4f}")
```

## 常见坑点与扩展阅读

!!! warning "常见坑点"
    1. **测试集出现训练集未见过的类别导致程序崩溃**：`OneHotEncoder` 务必设置 `handle_unknown="ignore"`，避免线上遇到新城市/新机型时直接抛异常。
    2. **轻信树模型默认的 `feature_importances_`（MDI）**：基于不纯度减少（Mean Decrease in Impurity）的重要性会严重高估高基数连续特征甚至随机噪声列；筛选特征时请优先使用验证集上的 **Permutation Importance** 或 **SHAP**。
    3. **离线特征计算与线上推理逻辑不一致（Training-Serving Skew）**：将全部预处理逻辑封装进统一可序列化的 `Pipeline` 或 Feature Store，确保训练与线上推理执行完全一致的代码路径。

- **扩展阅读**：Alice Zheng & Amanda Casari, *Feature Engineering for Machine Learning* (O'Reilly)；Scott M. Lundberg & Su-In Lee, *A Unified Approach to Interpreting Model Predictions (SHAP)* (NeurIPS 2017)。

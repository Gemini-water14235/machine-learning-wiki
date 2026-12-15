# 学习路线

机器学习横跨数学、统计学与计算机工程。为了避免在海量论文与框架中迷失，本页提供一条**循序渐进、理论与实战交替推进**的学习路线，并将每个阶段精准映射到本站词条。

## 全局路线图

```mermaid
flowchart TD
    S0["阶段 0：工具与约定<br/>Python / NumPy / 符号规范"] --> S1["阶段 1：数学基石<br/>矩阵求导 / MLE & MAP / 熵 / 凸优化"]
    S1 --> S2["阶段 2：经典监督与无监督<br/>线性模型 / 树与集成 / SVM / PCA"]
    S2 --> S3["阶段 3：评估与工程方法论<br/>偏差-方差 / CV / 指标 / 特征工程"]
    S3 --> S4["阶段 4：深度学习基础<br/>反向传播 / AdamW / CNN / Transformer"]
    S4 --> S5["阶段 5：前沿架构深潜<br/>LLM / MLA / MoE / Mamba / ViT / GNN / Diffusion"]
```

## 分阶段目标与推荐词条

### 阶段 1：建立数学直觉（1~2 周）

不必先通读大部头数学专著再动手，建议以**机器学习高频工具**为索引，边推导边用 NumPy 验证：

| 核心主题 | 需要掌握的能力 | 对应词条 |
| :--- | :--- | :--- |
| 线性代数与矩阵微积分 | 特征分解与 SVD 几何意义、标量对向量/矩阵求导 | [线性代数与矩阵微积分](../math/linear-algebra.md) |
| 概率论与统计推断 | 贝叶斯更新、极大似然（MLE）与最大后验（MAP）的等价正则化视角 | [概率论与统计推断](../math/probability.md) |
| 信息论基础 | 熵、交叉熵与 KL 散度，理解分类损失函数为何选择交叉熵 | [信息论基础](../math/information-theory.md) |
| 最优化方法 | 凸性判定、梯度下降收敛性、拉格朗日乘子与 KKT 条件 | [最优化方法](../math/optimization.md) |

### 阶段 2：掌握经典机器学习（2~3 周）

经典算法在表格数据、低资源场景与可解释性要求高的业务中仍是绝对主力，且凝聚了正则化、核方法与集成学习的核心思想：

1. **广义线性模型**：先通过 [线性回归与正则化](../ml/linear-regression.md) 理解闭式解与 $L_1/L_2$ 正则化，再经 [逻辑回归与 Softmax](../ml/logistic-regression.md) 过渡到概率判别模型。
2. **树模型与集成**：深入 [决策树与集成学习](../ml/tree-ensemble.md)，对比 Bagging（降方差）与 Boosting（降偏差），手推 GBDT 与 XGBoost 的二阶近似目标；随后进阶阅读 [GBDT 工业架构（XGBoost / LightGBM / CatBoost）](../ml/gbdt-architectures.md) 剖析直方图做差、GOSS/EFB 与对称树。
3. **最大间隔与核技巧**：通过 [支持向量机（SVM）](../ml/svm.md) 将拉格朗日对偶与核映射融会贯通。
4. **无监督表示**：在 [聚类与降维](../ml/unsupervised.md) 中掌握 K-Means 与 PCA 的两种等价推导。

### 阶段 3：构建严谨的实验与工程素养（1 周）

在真实竞赛与工业项目中，**评估体系与特征工程往往比换模型收益更大**：

- 利用 [偏差-方差权衡与泛化](../practice/bias-variance.md) 准确诊断欠拟合与过拟合。
- 通过 [评估指标与交叉验证](../practice/metrics-cv.md) 避免类别不平衡误判与数据泄漏（Data Leakage）。
- 借助 [特征工程指南](../practice/feature-engineering.md) 使用 `Pipeline` 封装可复现的数据预处理流程。

### 阶段 4：迈入深度学习与基础架构（3~4 周）

- **计算图与训练动力学**：精读 [神经网络与反向传播](../dl/backprop.md) 与 [优化器与正则化](../dl/optimizers-regularization.md)，理解为什么深度网络需要残差、归一化与 Warmup + Cosine 退火。
- **视觉归纳偏置**：通过 [卷积神经网络（CNN）](../dl/cnn.md) 掌握局部连接、权值共享、感受野与 ResNet 恒等映射。
- **现代序列与多模态基座**：研读 [注意力机制与 Transformer](../dl/transformer.md)，从缩放点积注意力、多头机制一路理解到位置编码（Sinusoidal / RoPE）与 Pre-Norm 架构。

### 阶段 5：现代前沿架构深潜（专题进阶）

掌握基础主干后，建议按研究/工程方向精读以下专项架构深潜词条（含精确张量流、复杂度核算与手写底层算子）：

| 专题方向 | 核心架构与底层机制 | 对应深度词条 |
| :--- | :--- | :--- |
| 表格工业引擎 | 直方图做差、二阶加权分位数、GOSS/EFB、Ordered TS 与对称树 | [GBDT 工业架构](../ml/gbdt-architectures.md) |
| 现代视觉骨干 | Pre-Act ResNetv2、ConvNeXt 大核与 LayerScale、ViT 与 Swin 移位窗口 | [现代视觉骨干架构](../dl/vision-architectures.md) |
| 图结构表示 | 稀疏 MPNN、GCN 谱归一化、GATv2 动态注意力修正与深层过平滑 | [图神经网络架构](../dl/gnn-architectures.md) |
| LLM 基座演进 | Pre-RMSNorm、SwiGLU 参数对齐、NTK/YaRN RoPE 长上下文外推与 QK-Norm | [现代 LLM 架构谱系](../dl/llm-architectures.md) |
| 访存与注意力优化 | Roofline 模型、GQA/MLA 矩阵吸收与解耦 RoPE、FlashAttention 在线 Softmax | [高效注意力与 KV Cache](../dl/efficient-attention.md) |
| 稀疏条件计算 | 细粒度 + 共享专家、路由坍缩与 Switch/Loss-Free 负载均衡 | [稀疏混合专家架构（MoE）](../dl/moe-architectures.md) |
| 线性序列建模 | 连续状态方程 ZOH 离散化、HiPPO/S4 与 Mamba 并行结合律前缀扫描 | [状态空间模型与 Mamba](../dl/ssm-mamba.md) |
| 隐变量生成底座 | ELBO 变分分解、闭式高斯 KL、重参数化与 VQ-VAE 直通量化（STE） | [变分自编码器（VAE / VQ-VAE）](../gen/vae.md) |
| 扩散与流匹配生成 | DDPM 闭式核、CFG、DiT `AdaLN-Zero` 与 Rectified Flow 直线 ODE 传输 | [扩散模型、DiT 与 Flow Matching](../gen/diffusion-dit.md) |

!!! tip "高效学习建议"
    - **手推一遍 + 手写一遍**：每个核心算法（如线性回归、逻辑回归、PCA、两层 MLP、单头自注意力）都建议先只用 `NumPy` 写出 30~60 行前向/反向逻辑，再与 `scikit-learn` / `PyTorch` 结果对齐。
    - **随时查阅符号表**：阅读推导遇到记号疑问时，可先对照 [数学符号约定](notation.md)。

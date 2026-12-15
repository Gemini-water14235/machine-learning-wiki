---
title: 首页
hide:
  - toc
---

# ML Wiki — 机器学习知识百科

<div class="mlwiki-hero" markdown>
## 系统、严谨、开源的机器学习中文知识库

**ML Wiki** 参考 [OI Wiki](https://oi-wiki.org/) 的百科式知识组织与阅读体验，致力于将分散在教材、论文与工程实践中的机器学习核心知识梳理为**结构清晰、推导严谨、代码可运行**的中文技术词条。

<div class="mlwiki-badge-row">
  <span class="mlwiki-badge">MkDocs Material</span>
  <span class="mlwiki-badge">LaTeX 完整推导</span>
  <span class="mlwiki-badge">NumPy / PyTorch 示例</span>
  <span class="mlwiki-badge">CC BY-SA 4.0</span>
</div>
</div>

## 知识体系导览

<div class="grid cards" markdown>

-   :material-compass-outline:{ .lg .middle } **导览与约定**

    ---

    零基础到进阶的学习路线图、全局数学符号约定与阅读指南，帮助建立统一的概念坐标系。

    [:octicons-arrow-right-24: 查看学习路线](intro/roadmap.md) · [数学符号约定](intro/notation.md)

-   :material-function-variant:{ .lg .middle } **数学基础**

    ---

    线性代数与矩阵微积分、概率推断（MLE/MAP）、信息论（熵与 KL 散度）以及凸优化与 KKT 条件。

    [:octicons-arrow-right-24: 进入数学基础](math/index.md)

-   :material-chart-scatter-plot:{ .lg .middle } **经典机器学习**

    ---

    线性与逻辑回归、正则化、决策树与集成学习、**XGBoost / LightGBM / CatBoost 工业架构拆解**、SVM、聚类与降维。

    [:octicons-arrow-right-24: 进入经典机器学习](ml/index.md) · [GBDT 工业架构](ml/gbdt-architectures.md)

-   :material-neural-network:{ .lg .middle } **深度学习与前沿架构**

    ---

    反向传播、AdamW/RMSNorm、**视觉骨干（ResNet/ConvNeXt/ViT/Swin）**、**GNN**，以及 **LLM 谱系、GQA/MLA、FlashAttention、MoE 与 Mamba**。

    [:octicons-arrow-right-24: 进入深度学习](dl/index.md) · [LLM 架构](dl/llm-architectures.md) · [MLA/FlashAttn](dl/efficient-attention.md)

-   :material-creation:{ .lg .middle } **生成式模型**

    ---

    四大生成范式与三难困境、**VAE / VQ-VAE** 变分与离散量化、**DDPM / Latent Diffusion U-Net / DiT（AdaLN-Zero）与 Flow Matching**。

    [:octicons-arrow-right-24: 进入生成式模型](gen/index.md) · [VAE](gen/vae.md) · [DiT / Flow Matching](gen/diffusion-dit.md)

-   :material-tools:{ .lg .middle } **评估与工程实践**

    ---

    偏差-方差分解、分类与回归评估指标、交叉验证防泄漏规范、特征工程与端到端建模清单。

    [:octicons-arrow-right-24: 进入工程实践](practice/index.md)

</div>

## 推荐学习路径

```mermaid
flowchart LR
    A["数学基础<br/>线代 / 概率 / 信息论 / 优化"] --> B["经典机器学习<br/>回归 / 树与 GBDT 架构 / SVM / PCA"]
    B --> C["评估与工程实践<br/>偏差方差 / 指标 / 特征工程"]
    B --> D["深度学习基础<br/>反向传播 / 优化器 / CNN / Transformer"]
    C --> D
    D --> E["前沿序列与视觉/图架构<br/>LLM / MLA / MoE / Mamba / Swin / GNN"]
    D --> F["生成式模型架构<br/>VAE / VQ-VAE / DiT / Flow Matching"]
```

## 本站阅读说明

!!! tip "每篇词条的标准结构"
    为便于快速查阅与系统复习，本站核心词条统一采用以下五段式编排：

    1. **概念与直观理解**：剥离繁杂记号，先讲清算法要解决什么问题以及核心直觉。
    2. **数学原理与推导**：给出严格的目标函数、梯度或对偶推导（长推导默认置于折叠块中，方便按需展开）。
    3. **算法流程与 Python 实现**：提供不依赖黑盒的 NumPy 核心实现，以及 `scikit-learn` / `PyTorch` 工程调用对照。
    4. **复杂度、优缺点与适用场景**：以对比表格清晰呈现与其他方法的取舍。
    5. **常见面试与工程坑点**：总结实践中容易踩雷的细节与扩展阅读资料。

!!! note "快捷键与搜索提示"
    - 按 ++s++ 或 ++slash++ 可随时唤起中英文全文检索，支持按公式术语、算法缩写（如 `SVD`、`GBDT`、`AdamW`、`RoPE`）快速定位。
    - 点击右上角月亮/太阳图标可在**浅色学术模式**与**深色护眼模式**之间切换。

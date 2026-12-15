# 深度学习

深度学习通过堆叠多层可微非线性变换，将手工特征工程转化为端到端的**表示学习（Representation Learning）**。本板块采用“**基础与动力学 → 视觉与图结构架构 → 序列与大模型（LLM）架构**”的三级知识树组织，涵盖底层原理与现代前沿架构深潜。

## 一、基础与训练动力学

<div class="grid cards" markdown>

-   **神经网络与反向传播**

    ---

    多层感知机、现代激活函数（ReLU / GELU / SwiGLU）、计算图与反向模式自动微分，以及梯度消失/爆炸。

    [:octicons-arrow-right-24: 阅读全文](backprop.md)

-   **优化器与正则化**

    ---

    Momentum、RMSProp、Adam 与 AdamW 解耦权重衰减，BatchNorm / LayerNorm / RMSNorm 与 Dropout。

    [:octicons-arrow-right-24: 阅读全文](optimizers-regularization.md)

</div>

## 二、视觉与图结构架构

<div class="grid cards" markdown>

-   **卷积神经网络（CNN）基础**

    ---

    卷积与池化运算、感受野计算公式、LeNet 到 ResNet 残差连接的演进逻辑与 PyTorch 实现。

    [:octicons-arrow-right-24: 阅读全文](cnn.md)

-   **现代视觉骨干演进（ResNetv2 / ConvNeXt / ViT / Swin）**

    ---

    Pre-Act 恒等流、$7\times 7$ 大核倒残差与 LayerScale、全局 MSA vs 窗口 W-MSA 精确 FLOPs 推导及 Cyclic Shift 掩码算子。

    [:octicons-arrow-right-24: 架构深潜](vision-architectures.md)

-   **图神经网络架构（GCN / GATv2 / GraphSAGE / MPNN）**

    ---

    稀疏消息传递范式、GCN 谱归一化、GAT 静态注意力缺陷证明与 GATv2 修正、深层过平滑谱分析与 1-WL 边界。

    [:octicons-arrow-right-24: 架构深潜](gnn-architectures.md)

</div>

## 三、序列与大模型（LLM）架构

<div class="grid cards" markdown>

-   **注意力机制与 Transformer 基础**

    ---

    从 RNN 瓶颈到缩放点积注意力、多头注意力、正弦与旋转位置编码（RoPE）及 Pre-Norm 架构基础。

    [:octicons-arrow-right-24: 阅读全文](transformer.md)

-   **现代 LLM 架构谱系（GPT → LLaMA / Qwen / DeepSeek）**

    ---

    Pre-RMSNorm、SwiGLU $\frac{8}{3}d$ 参数对齐、$16\Phi$ 混合精度显存核算、NTK/YaRN 长上下文外推与 QK-Norm。

    [:octicons-arrow-right-24: 架构深潜](llm-architectures.md)

-   **高效注意力与 KV Cache（MQA / GQA / MLA / FlashAttention）**

    ---

    Roofline 访存带宽墙、DeepSeek MLA 低秩压缩/矩阵吸收定理/解耦 RoPE、FlashAttention 在线 Softmax 分块 IO 复杂度。

    [:octicons-arrow-right-24: 架构深潜](efficient-attention.md)

-   **稀疏混合专家架构（MoE / DeepSeekMoE）**

    ---

    细粒度 + 共享专家组合红利、路由坍缩与 Switch 辅助损失证明、无辅助损失动态偏置负载均衡与 Router Z-Loss。

    [:octicons-arrow-right-24: 架构深潜](moe-architectures.md)

-   **状态空间模型与线性序列（HiPPO / S4 / Mamba）**

    ---

    连续状态方程 ZOH 离散化、S4 卷积/递推双模态、Mamba 选择性机制与 $\mathcal{O}(\log L)$ 并行结合律前缀扫描。

    [:octicons-arrow-right-24: 架构深潜](ssm-mamba.md)

</div>

> 生成式模型专项架构（**VAE / VQ-VAE**、**DDPM / Latent Diffusion / DiT / Flow Matching**）请访问独立板块：[生成式模型](../gen/index.md)。

## 深度架构演进全景

```mermaid
flowchart LR
    MLP["MLP & 反向传播"] --> CNN["CNN / ResNetv2 / ConvNeXt"]
    MLP --> GNN["MPNN / GCN / GATv2"]
    MLP --> TRANS["Transformer 基础"]
    CNN --> VIT["ViT / Swin 分层视觉"]
    TRANS --> VIT
    TRANS --> LLM["现代 LLM (RoPE / SwiGLU)<br/>+ MLA / FlashAttention"]
    LLM --> MOE["稀疏 MoE<br/>(DeepSeekMoE)"]
    TRANS --> SSM["状态空间模型<br/>S4 / Mamba / Hybrid"]
    VIT --> GEN["生成式架构<br/>VAE / DiT / Flow Matching"]
    TRANS --> GEN
```

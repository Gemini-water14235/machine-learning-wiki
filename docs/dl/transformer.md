# 注意力机制与 Transformer

## 概念与直观理解

传统的循环神经网络（RNN / LSTM）按时间步 $t = 1, 2, \dots, L$ 顺序更新隐状态 $\mathbf{h}_t$，存在两大根本瓶颈：

1. **串行依赖难以并行**：必须算完第 $t-1$ 步才能算第 $t$ 步，无法充分利用 GPU 大规模并行算力；
2. **长距离信息衰减**：相距 $L$ 个 token 的语义需要穿越 $\mathcal{O}(L)$ 步压缩传递，极易遗忘早期上下文。

**Transformer**（*Attention Is All You Need*, 2017）彻底抛弃了循环与卷积结构，完全基于**自注意力机制（Self-Attention）**构建：序列中任意两个 token 之间均建立长度为 $\mathcal{O}(1)$ 的直接连接，并可在训练时沿序列维度全并行计算。今天几乎所有主流大语言模型（GPT、Gemini、Claude、LLaMA）与视觉/多模态基座模型（ViT）均建立在 Transformer 之上。

## 数学原理与推导

### 1. 缩放点积注意力（Scaled Dot-Product Attention）

给定输入序列表示 $\mathbf{X} \in \mathbb{R}^{L \times d_{\mathrm{model}}}$，通过三个可学习线性投影生成查询（Query）、键（Key）与值（Value）：

$$
\mathbf{Q} = \mathbf{X}\mathbf{W}_Q, \qquad \mathbf{K} = \mathbf{X}\mathbf{W}_K, \qquad \mathbf{V} = \mathbf{X}\mathbf{W}_V
$$

其中 $\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{L \times d_k}$，$\mathbf{V} \in \mathbb{R}^{L \times d_v}$。缩放点积注意力定义为：

$$
\operatorname{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{softmax}\!\left( \frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M} \right) \mathbf{V}
$$

其中 $\mathbf{M}$ 为可选掩码矩阵（自回归 Decoder 中将未来位置上三角置为 $-\infty$，防止偷看未来 token，称为 **Causal Mask**）。

??? note "关键推导：为什么要除以 $\sqrt{d_k}$？"
    假设 $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_k}$ 的各分量独立同分布，均值为 $0$、方差为 $1$，则它们的内积 $s = \mathbf{q}^\top \mathbf{k} = \sum_{j=1}^{d_k} q_j k_j$ 满足：

    $$
    \mathbb{E}[s] = 0, \qquad \operatorname{Var}(s) = \sum_{j=1}^{d_k} \operatorname{Var}(q_j)\operatorname{Var}(k_j) = d_k
    $$

    当 $d_k$ 较大（如 $64$ 或 $128$）时，内积的标准差膨胀为 $\sqrt{d_k}$，大数值送入 Softmax 后分布会急剧尖锐化（接近 one-hot），落入梯度几乎为零的饱和区导致训练停滞。除以 $\sqrt{d_k}$ 恰好将方差重新拉回 $1$，保证 Softmax 梯度健康流动。

### 2. 多头注意力（Multi-Head Attention, MHA）

单头注意力只能聚焦于一种语义关联模式。多头注意力将 $d_{\mathrm{model}}$ 拆分为 $h$ 个并行子空间（通常 $d_k = d_v = d_{\mathrm{model}} / h$），各自独立计算注意力后再拼接投影：

$$
\operatorname{MHA}(\mathbf{X}) = \operatorname{Concat}(\operatorname{head}_1, \dots, \operatorname{head}_h)\mathbf{W}_O, \qquad \operatorname{head}_i = \operatorname{Attention}(\mathbf{X}\mathbf{W}_{Q,i}, \mathbf{X}\mathbf{W}_{K,i}, \mathbf{X}\mathbf{W}_{V,i})
$$

为降低大模型自回归推理时的 **KV Cache** 显存带宽压力，现代 LLM 广泛采用 **GQA（Grouped-Query Attention）**：多个 Query 头共享同一组 Key/Value 头，在几乎不损精度的前提下大幅压缩 KV 缓存体积。

### 3. 位置编码（Positional Encoding）与 RoPE

纯自注意力对输入序列具有**置换等变性**（打乱词序输出仅跟着打乱，模型分不清“猫追狗”和“狗追猫”），因此必须显式注入位置信息：

- **正弦绝对位置编码（原始 Transformer）**：利用不同频率的正余弦波为位置 $p$ 生成唯一编码向量并与词嵌入相加：

$$
\mathrm{PE}_{(p, 2i)} = \sin\!\left(\frac{p}{10000^{2i/d}}\right), \qquad \mathrm{PE}_{(p, 2i+1)} = \cos\!\left(\frac{p}{10000^{2i/d}}\right)
$$

- **旋转位置编码（RoPE，现代 LLM 主流）**：不加到输入嵌入上，而是将 $\mathbf{q}_m, \mathbf{k}_n$ 的相邻二维分量视作复平面向量，分别旋转角度 $m\theta_i$ 与 $n\theta_i$。利用旋转矩阵的正交性，内积天然仅依赖于**相对位置差 $(m - n)$**：

$$
\langle \mathbf{R}_m \mathbf{q}_m,\; \mathbf{R}_n \mathbf{k}_n \rangle = \mathbf{q}_m^\top \mathbf{R}_{n-m} \mathbf{k}_n
$$

  RoPE 兼具绝对位置实现之简洁与相对位置外推之优雅，已成为 LLaMA、Qwen、Gemma 等模型的标配。

### 4. Transformer Block 架构（Pre-Norm vs Post-Norm）

```mermaid
flowchart TB
    X["输入隐藏状态 X (B, L, d)"] --> LN1["RMSNorm / LayerNorm"]
    LN1 --> MHA["Multi-Head Self-Attention<br/>(+ RoPE & Causal Mask)"]
    X --> ADD1(("+ 残差连接"))
    MHA --> ADD1
    ADD1 --> LN2["RMSNorm / LayerNorm"]
    LN2 --> FFN["前馈网络 FFN<br/>(MLP / SwiGLU)"]
    ADD1 --> ADD2(("+ 残差连接"))
    FFN --> ADD2
    ADD2 --> OUT["输出隐藏状态 (B, L, d)"]
```

原始论文使用 **Post-Norm**（`LayerNorm(x + Sublayer(x))`），深层训练时容易梯度不稳定、极度依赖精细 Warmup；现代深层 Transformer 几乎全部采用上图所示的 **Pre-Norm**（`x + Sublayer(Norm(x))`），保留了无阻碍的纯恒等残差主干，使数十至上百层网络开箱即稳。

## 代码示例（PyTorch 多头因果自注意力模块）

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """标准多头因果自注意力（Decoder-Only Transformer 核心组件）"""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv_proj(x).view(B, L, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # 各自形状 (B, L, H, d_head)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # (B, H, L, d_head)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, L, L)
        causal_mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))

        attn = self.dropout(F.softmax(scores, dim=-1))
        out = (attn @ v).transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(out)


if __name__ == "__main__":
    attn = CausalSelfAttention(d_model=256, n_heads=8)
    x = torch.randn(2, 32, 256)
    y = attn(x)
    print("Output shape:", tuple(y.shape))  # (2, 32, 256)
```

## 三大 Transformer 架构族对比

| 架构类型 | 注意力可见性 | 典型代表 | 核心擅长任务 |
| :--- | :--- | :--- | :--- |
| **Encoder-Only** | 双向全可见 | BERT、RoBERTa、ViT | 语义理解、分类、向量检索（Embedding） |
| **Decoder-Only** | 单向因果掩码（Causal） | GPT、LLaMA、Gemini、Qwen | 通用文本生成、代码、推理与多模态对话 |
| **Encoder-Decoder** | 编码器双向 + 解码器因果与交叉注意力 | T5、BART、Whisper | 机器翻译、语音转写、特定条件生成 |

## 常见坑点与扩展阅读

!!! warning "常见坑点"
    1. **二次复杂度 $\mathcal{O}(L^2)$ 显存爆炸**：显式构造 $L \times L$ 注意力矩阵在长上下文（如 $L = 32\mathrm{k}$）下会耗尽显存；生产环境中应直接调用 PyTorch 2.0+ 内置的 `F.scaled_dot_product_attention`（自动路由至 **FlashAttention**，通过 SRAM 分块重计算将显存降至 $\mathcal{O}(L)$）。
    2. **自回归推理不做 KV Cache**：每生成一个新 token 若重新计算全部历史 token 的 K/V，推理复杂度将从 $\mathcal{O}(L^2)$ 恶化为 $\mathcal{O}(L^3)$。
    3. **Mask 数值用 `-1e9` 在 FP16 下溢出**：FP16 最大值仅 `65504`，写入 `-1e9` 会变为 `-inf` 甚至引发 `NaN`；务必使用 `float("-inf")` 或 `torch.finfo(scores.dtype).min`。

- **扩展阅读**：Ashish Vaswani et al., *Attention Is All You Need* (NeurIPS 2017)；Jianlin Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021)；Tri Dao et al., *FlashAttention* (NeurIPS 2022)。

!!! tip "前沿序列与大模型架构子词条"
    本页覆盖 Transformer 的基础机制；如需深入现代百亿/千亿基座架构与硬件底层算子，请继续阅读以下 4 篇专项深潜子词条：

    - [现代大语言模型架构谱系（GPT → LLaMA / Qwen / DeepSeek）](llm-architectures.md) — SwiGLU 参数对齐、$16\Phi$ 显存核算、NTK/YaRN RoPE 外推与 QK-Norm
    - [高效注意力与 KV Cache 架构（MQA / GQA / MLA / FlashAttention）](efficient-attention.md) — Roofline 访存墙、MLA 矩阵吸收与解耦 RoPE、Online Softmax 分块 IO 推导
    - [稀疏混合专家架构（MoE）](moe-architectures.md) — 共享 + 细粒度专家、Switch 辅助损失与 Loss-Free 无辅助损失均衡
    - [状态空间模型与线性序列架构（HiPPO / S4 / Mamba）](ssm-mamba.md) — ZOH 离散化、选择性机制与 $\mathcal{O}(\log L)$ 并行结合律扫描

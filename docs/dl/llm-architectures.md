# 现代大语言模型架构谱系（GPT → LLaMA / Qwen / DeepSeek）

> 本文承接 [注意力机制与 Transformer 基础](transformer.md)，从**归一化动力学、SwiGLU 参数对齐、RoPE 长上下文频域外推、参数与显存精确核算**等系统工程维度，拆解从 GPT-2 到 LLaMA-3 / Qwen-2.5 / DeepSeek-V3 的每一处关键结构演进。

## 演进动机与瓶颈量化

2017 年原始 Transformer 是为机器翻译设计的 Encoder-Decoder 架构，而在扩展至百亿、千亿参数基座语言模型（LLM）时，三类工程与数值瓶颈推动全行业向**现代化 Decoder-Only** 架构高度收敛：

1. **监督信号利用率与零样本泛化**：BERT 等 Masked LM 仅对 15% 的 `[MASK]` token 计算交叉熵损失，而因果自回归 Decoder-Only 对序列中 **100% 的 token** 计算预测梯度，在相同计算预算下有效样本效率高出一个量级，且天然统一一切文本/代码/推理生成任务。
2. **Post-Norm 深层梯度失衡**：Post-Norm（$\mathbf{x}_{l+1} = \operatorname{LN}(\mathbf{x}_l + \mathcal{F}(\mathbf{x}_l))$）在深层反向传播时，靠近输出层的梯度范数远大于底层，学习率稍大即出现 Loss Spike 崩溃；改用 **Pre-RMSNorm** 保留恒等残差通路后，需配合输出投影按 $1/\sqrt{2L}$ 缩放初始化来抑制前向方差随深度 $\propto \sqrt{L}$ 的膨胀。
3. **长上下文与低精度训练失稳**：绝对位置编码完全无法外推超过训练长度 $L_{\mathrm{train}}$；BF16 混合精度在高学习率下容易发生注意力 Logits 爆发（Attention Logit Growth）导致 Softmax 熵坍缩。

## 架构数据流与参数/显存精确核算

```mermaid
flowchart LR
    subgraph GPT2["经典 GPT-2 Block (2019)"]
        G0["X (B, L, d)"] --> G1["LayerNorm (有均值/偏置)"]
        G1 --> G2["MHA (绝对位置编码 + Bias)"]
        G0 --> GA1(("+"))
        G2 --> GA1
        GA1 --> G3["LayerNorm"]
        G3 --> G4["FFN: Linear(d->4d) -> GELU -> Linear(4d->d)"]
        GA1 --> GA2(("+"))
        G4 --> GA2
    end

    subgraph Modern["现代 LLM Block (LLaMA-3 / Qwen / Gemma)"]
        M0["X (B, L, d)"] --> M1["RMSNorm (无均值/无偏置)"]
        M1 --> M2["GQA / MLA + QK-Norm<br/>+ FP32 RoPE (NTK/YaRN)"]
        M0 --> MA1(("+"))
        M2 --> MA1
        MA1 --> M3["RMSNorm"]
        M3 --> M4["SwiGLU FFN<br/>W_gate, W_up: (d -> 8/3 d)<br/>W_down: (8/3 d -> d)"]
        MA1 --> MA2(("+"))
        M4 --> MA2
    end
```

### 单层参数量、静态显存与训练 FLOPs 精确公式

设隐藏维度为 $d$、Query 头数为 $H$、KV 头数为 $H_{\mathrm{kv}}$、单头维度 $d_h = d / H$、SwiGLU 中间维度为 $d_{\mathrm{ff}}$、总层数为 $L$、词表大小为 $V$（省略极小的 RMSNorm 参数 $2d$）：

1. **单层注意力参数量**（含 $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V, \mathbf{W}_O$，无偏置）：

$$
\Phi_{\mathrm{attn}} = d \cdot (H d_h) + 2 \cdot d \cdot (H_{\mathrm{kv}} d_h) + (H d_h) \cdot d = 2d^2 + 2 d \cdot d_{\mathrm{kv}}
$$

2. **SwiGLU FFN 参数量与为何取 $\frac{8}{3}d$ 对齐**：
   经典两层 FFN（$d \to 4d \to d$）参数量为 $2 \times 4d^2 = 8d^2$。SwiGLU 包含三个无偏置线性矩阵 $\mathbf{W}_{\mathrm{gate}}, \mathbf{W}_{\mathrm{up}} \in \mathbb{R}^{d \times d_{\mathrm{ff}}}$ 与 $\mathbf{W}_{\mathrm{down}} \in \mathbb{R}^{d_{\mathrm{ff}} \times d}$：

$$
\operatorname{SwiGLU}(\mathbf{x}) = \left( \operatorname{SiLU}(\mathbf{x}\mathbf{W}_{\mathrm{gate}}) \odot (\mathbf{x}\mathbf{W}_{\mathrm{up}}) \right) \mathbf{W}_{\mathrm{down}}
$$

   其参数量为 $3 d \cdot d_{\mathrm{ff}}$。为保持与经典 FFN 完全一致的参数预算 $3 d \cdot d_{\mathrm{ff}} = 8d^2$，解得 $d_{\mathrm{ff}} = \frac{8}{3}d$（工程上为适配 Tensor Core 矩阵乘法分块，常向上取整至 `256` 的整数倍）。

3. **混合精度训练静态模型显存（AdamW + BF16）**：
   设模型总参数量为 $\Phi$：
   - BF16 权重：$2\Phi$ Bytes；BF16 梯度：$2\Phi$ Bytes；
   - FP32 Master Weights（用于累加微小更新防下溢）：$4\Phi$ Bytes；
   - FP32 AdamW 一阶矩 $\mathbf{m}$ 与二阶矩 $\mathbf{v}$：$4\Phi + 4\Phi = 8\Phi$ Bytes。
   总静态模型状态显存高达 **$16\Phi$ Bytes**（例如 7B 模型仅模型状态不含激活值就需 **112 GB**，必须依赖 ZeRO / FSDP 分片）。
4. **单次前向 + 反向训练 FLOPs 估算**：
   每 token 前向矩阵乘法约 $2\Phi$ FLOPs，反向约 $4\Phi$ FLOPs（激活梯度 + 权重梯度），总计约 $6\Phi T$ FLOPs（若开启梯度重计算 Activation Checkpointing 则增加一次前向，约 $8\Phi T$）。

## 关键数学机制推导

### 1. RoPE 频域机制与长上下文外推（PI / NTK / YaRN）

对二维子空间 $(x_{2i}, x_{2i+1})$，RoPE 将位置 $m$ 编码为角速度 $\theta_i = b^{-2i/d}$（默认底数 $b = 10000$，LLaMA-3 / Qwen 增至 $500{,}000 \sim 1{,}000{,}000$）的复平面旋转：

$$
\mathbf{R}_{\Theta, m}^{(i)} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}
$$

其中低下标 $i$ 对应**高频短波长**（捕捉相邻词序），高下标 $i$ 对应**低频长波长** $\lambda_i = \frac{2\pi}{\theta_i}$（捕捉长距离全局位置）。

??? note "推导：从位置插值（PI）到 NTK-Aware 缩放与 YaRN 温度补偿"
    假设预训练上下文长度为 $L$，欲扩展至 $L' = s \cdot L$（扩展倍数 $s > 1$）：

    1. **为什么直接外推会崩溃？**
       对于波长大于训练长度的低频维度（$\lambda_i > L$），模型训练时从未见过超过 $L\theta_i$ 的旋转角，推理时位置 $m > L$ 进入未见相位区间导致注意力分数剧烈失真。

    2. **线性位置插值（Position Interpolation, PI）**：将所有位置等比压缩 $m \mapsto m / s$（等价 $\theta'_i = \theta_i / s$）。虽然所有相位都回到了训练区间内，但高频维度的相邻 token 夹角也被压缩了 $s$ 倍，破坏了模型区分紧邻词序的局部辨别力！

    3. **NTK-Aware Base Scaling**：根据神经正切核（NTK）频域理论，不应压缩高频，而应主要拉伸低频。直接增大 RoPE 基频底数：

    $$
    b' = b \cdot s^{\frac{d}{d - 2}} \implies \theta'_i = (b')^{-2i/d} = \theta_i \cdot s^{-\frac{2i}{d-2}}
    $$

    - 当 $i = 0$（最高频）时，$s^0 = 1$，完全保留相邻 token 分辨率；
    - 当 $i = d/2 - 1$（最低频）时，频率精确缩放 $1/s$，与 PI 一致！

    4. **YaRN（Yet another RoPE extensioN）**：按每个维度在原训练长度内旋转的完整圈数 $r(i) = L / \lambda_i$ 划分三个频段——高频段（$r > \beta$）完全不插值、低频段（$r < \alpha$）完全线性插值、中频段平滑线性过渡；同时由于长上下文下注意力熵增大，对注意力点积引入解析温度缩放系数 $\frac{1}{\sqrt{t}} = 0.1 \ln s + 1$，在极少微调步数下即可将上下文外推 $8\times \sim 32\times$。

### 2. QK-Norm 与 Logit Soft-Capping

随着模型加宽、学习率增大，查询与键的范数 $\|\mathbf{q}\|, \|\mathbf{k}\|$ 在训练中可能无界漂移，导致 $\mathbf{q}^\top \mathbf{k} / \sqrt{d_h}$ 过大而触发 Softmax 梯度消失：

- **QK-Norm**（ViT-22B / Gemma-2 / Qwen-3）：在应用 RoPE 前，对每个注意力头的 $\mathbf{q}, \mathbf{k}$ 单独执行 `RMSNorm`，将内积上界硬约束在 $\mathcal{O}(\sqrt{d_h})$；
- **Logit Soft-Capping**（Gemma-2）：对注意力 logits 或输出词表 logits 施加平滑截断 $z \leftarrow c \cdot \tanh(z / c)$（如 $c = 50.0$），彻底杜绝异常极值诱发的 Loss Spike。

## 底层算子级 PyTorch 实现（NTK-RoPE + QK-Norm + SwiGLU 现代解码器块）

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 在 FP32 下求方差以防止 BF16 下溢
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed.type_as(x)) * self.weight


class RotaryEmbedding(nn.Module):
    """支持 NTK-Aware 底数缩放的 FP32 高精度 RoPE"""

    def __init__(self, d_head: int, base: float = 500_000.0, ntk_scale: float = 1.0) -> None:
        super().__init__()
        scaled_base = base * (ntk_scale ** (d_head / (d_head - 2)))
        inv_freq = 1.0 / (scaled_base ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, H, L, d_head) -> 在 FP32 计算相位避免长上下文 BF16 量化步长丢失
        t = torch.arange(seq_len, device=x.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)              # (L, d_head / 2)
        cos = freqs.cos()[None, None, :, :].to(x.dtype)
        sin = freqs.sin()[None, None, :, :].to(x.dtype)
        return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return rotated.flatten(-2)


class SwiGLUFFN(nn.Module):
    """参数对齐 8*d^2 的门控前馈网络"""

    def __init__(self, d_model: int, multiple_of: int = 256) -> None:
        super().__init__()
        hidden = int(2 * (4 * d_model) / 3)
        hidden = multiple_of * ((hidden + multiple_of - 1) // multiple_of)
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ModernLLMDecoderBlock(nn.Module):
    """Pre-RMSNorm + GQA + QK-Norm + NTK-RoPE + SwiGLU 标准现代解码器层"""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        assert n_heads % n_kv_heads == 0
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.d_head = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.norm1 = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.rope = RotaryEmbedding(self.d_head)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        q = self.q_norm(self.wq(h).view(B, L, self.n_heads, self.d_head)).transpose(1, 2)
        k = self.k_norm(self.wk(h).view(B, L, self.n_kv_heads, self.d_head)).transpose(1, 2)
        v = self.wv(h).view(B, L, self.n_kv_heads, self.d_head).transpose(1, 2)

        cos, sin = self.rope(q, L)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        # GQA KV 头广播复制
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(attn_out.transpose(1, 2).contiguous().view(B, L, D))
        x = x + self.ffn(self.norm2(x))
        return x


if __name__ == "__main__":
    blk = ModernLLMDecoderBlock(d_model=512, n_heads=8, n_kv_heads=2)
    out = blk(torch.randn(2, 64, 512))
    print("ModernLLMDecoderBlock out:", tuple(out.shape))
```

## 主流开源 LLM 架构特征全景对比

| 模型家族 | 归一化位置与类型 | 注意力机制 | 位置编码 | FFN 架构 | 特色工程设计 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPT-2 (2019)** | Pre-LayerNorm | MHA | 可学习绝对编码 | GELU ($4d$) | 共享输入输出 Embedding，含 Bias |
| **LLaMA-3 (2024)** | Pre-RMSNorm | GQA ($H_{\mathrm{kv}}=8$) | RoPE ($b=500\mathrm{k}$) | SwiGLU | 128k BPE 词表，无偏置，Untied Head |
| **Qwen-2.5 (2024)** | Pre-RMSNorm | GQA（保留 QKV Bias） | RoPE ($b=10^6$) + YaRN | SwiGLU | 保留 QKV 偏置增强长度外推，152k 词表 |
| **Gemma-2 (2024)** | Pre + Post RMSNorm | 局部滑动窗与全局 GQA 交替 | RoPE | GeGLU | 注意力与输出 Logit Soft-Capping |
| **DeepSeek-V3 (2024)** | Pre-RMSNorm | **MLA（低秩潜空间压缩）** | 解耦 RoPE + YaRN | **DeepSeekMoE** | 无辅助损失负载均衡 + Multi-Token Prediction |

## 工业训练与推理失效模式

!!! warning "典型失效模式与排查清单"
    1. **BF16 下长上下文 RoPE 相位精度崩塌**：BF16 仅有 7 位尾数，当位置索引 $m > 32{,}768$ 时相邻整数在 BF16 中会四舍五入成相同值（步长量化误差达 256），导致长文本位置编码彻底失效。**铁律**：`t`、`inv_freq` 与 `cos/sin` 必须在 `torch.float32` 下计算完毕后再转回 BF16。
    2. **Attention Sink（注意力汇聚现象）**：由于 Softmax 强制所有位置权重和为 1，当模型无需关注任何历史内容时，会把大量冗余注意力分数倾倒在序列第 0 个初始 token（如 `<bos>`）上；在滑动窗口推理（StreamingLLM）中如果丢弃前 4 个初始 token，困惑度会瞬间爆炸。
    3. **词表过大时 Tied Embeddings 的梯度冲突**：当词表扩充至 $128\mathrm{k}\sim 256\mathrm{k}$ 时，输入嵌入与输出分类头共享权重会引发罕见词梯度干扰，现代大模型（如 LLaMA-3 70B）普遍改为 **Untied Embeddings**。

- **扩展阅读**：Hugo Touvron et al., *LLaMA* & *The Llama 3 Herd of Models* (2024)；Bowen Peng et al., *YaRN: Efficient Context Window Extension of Large Language Models* (ICLR 2024)；进一步深入底层注意力与稀疏计算请阅读 [高效注意力与 KV Cache](efficient-attention.md) 与 [稀疏混合专家架构（MoE）](moe-architectures.md)。

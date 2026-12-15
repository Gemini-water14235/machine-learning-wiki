# 高效注意力与 KV Cache 架构（MQA / GQA / MLA / FlashAttention）

> 本文承接 [注意力机制与 Transformer 基础](transformer.md) 与 [现代 LLM 架构谱系](llm-architectures.md)，聚焦大模型训练与推理的两大核心物理瓶颈：**自回归解码期的 KV Cache 显存带宽墙**，以及 **GPU HBM/SRAM 层级存储上的二次访存墙**。

## 演进动机与瓶颈量化（Roofline 视角）

大模型自回归生成包含两个物理特性完全相反的阶段：

- **预填充阶段（Prefill）**：一次性并行处理长度为 $S$ 的 Prompt，矩阵乘法维度为 $(B S, d) \times (d, d)$，算术强度（FLOPs / Byte）高，属于 **Compute-Bound（算力受限）**。
- **逐词解码阶段（Decode）**：每次只生成 1 个新 token（$L_q = 1$），却必须把之前全部 $S$ 个历史 token 缓存的 Key 和 Value 从 GPU 高带宽显存（HBM）完整搬运到片上计算单元做向量-矩阵乘（GEMV），算术强度低至 $\approx 1$ FLOP/Byte（远低于现代 GPU 约 $200\sim 300$ 的脊点），彻底沦为 **Memory-Bandwidth-Bound（访存带宽受限）**！

### 标准 MHA 的 KV Cache 显存定量核算

对于 $L$ 层、$H_{\mathrm{kv}}$ 个 KV 头、单头维度 $d_h$ 的 BF16（2 字节）模型，批大小 $B$、序列长 $S$ 时的 KV Cache 总字节数为：

$$
\text{Memory}_{\mathrm{KV}} = \underbrace{2}_{\text{K 和 V}} \times \underbrace{2\text{ B}}_{\text{BF16}} \times L \times H_{\mathrm{kv}} \times d_h \times B \times S = 4 L H_{\mathrm{kv}} d_h B S \text{ Bytes}
$$

**实例计算**：以 70B 参数标准 MHA（$L=80, H_{\mathrm{kv}}=64, d_h=128$）为例，仅单条 32k 上下文请求（$B=1, S=32{,}768$）的 KV Cache 就高达 **$85.9\text{ GB}$**；若并发 $B=16$，则需 **$1.37\text{ TB}$** 显存，远远超过 70B 模型权重本身（$140\text{ GB}$）！

## 架构数据流对比（MHA → MQA → GQA → MLA）

```mermaid
flowchart TB
    subgraph GQA_Block["MHA / GQA / MQA：通过减少 KV 头数压缩缓存"]
        X1["h_t (B, 1, d)"] --> Q1["W_Q -> H 个 Q 头"]
        X1 --> KV1["W_K, W_V -> H_kv 个 KV 头<br/>(MHA: H | GQA: G | MQA: 1)"]
        KV1 --> C1["KV Cache 存: 2 * H_kv * d_h / token"]
    end

    subgraph MLA_Block["MLA (DeepSeek-V2/V3)：低秩联合压缩 + 解耦 RoPE + 矩阵吸收"]
        X2["h_t (B, 1, d)"] --> DKV["W^{DKV} 降维投影<br/>c_t^{KV} (d_c << H*d_h)"]
        X2 --> KR["W^{KR} + RoPE<br/>共享位置键 k_t^R (d_h^R)"]
        DKV --> C2["MLA Cache 仅存:<br/>[c_t^{KV}, k_t^R] 共 (d_c + d_h^R) / token"]
        X2 --> Q2["Q 投影 + 吸收矩阵 W^{UK}<br/>直接与潜在向量 c_j^{KV} 点积！"]
        C2 --> Q2
    end
```

## 关键数学机制推导

### 1. MLA（多头潜在注意力）：矩阵吸收定理与解耦 RoPE

MQA/GQA 简单粗暴地削减 KV 头数，在极端压缩比下容易损伤模型表达力。DeepSeek-V2/V3 提出的 **MLA（Multi-Head Latent Attention）**保留完整的 $H$ 个多头表达力，转而将所有头的 Key 和 Value 联合压缩进一个极窄的低秩潜空间向量 $\mathbf{c}_t^{KV} \in \mathbb{R}^{d_c}$（例如 $d_c = 512$，仅为原 MHA KV 维度 $16384$ 的 **3.1%**）：

$$
\mathbf{c}_t^{KV} = \mathbf{W}^{DKV} \mathbf{h}_t \in \mathbb{R}^{d_c}, \qquad \mathbf{k}_t^C = \mathbf{W}^{UK} \mathbf{c}_t^{KV}, \qquad \mathbf{v}_t^C = \mathbf{W}^{UV} \mathbf{c}_t^{KV}
$$

如果在推理解码时每次再把 $\mathbf{c}_j^{KV}$ 解压回高维 $\mathbf{k}_j^C, \mathbf{v}_j^C$，计算量与临时显存依然巨大。MLA 的精髓在于**推理期矩阵吸收（Matrix Absorption）**与**解耦 RoPE（Decoupled RoPE）**：

??? note "推导：MLA 矩阵吸收恒等式与为何必须解耦 RoPE？"
    **1. 无位置编码内容的矩阵吸收**：
    对第 $i$ 个注意力头，记上投影切片为 $\mathbf{W}_i^{UK}, \mathbf{W}_i^{UV} \in \mathbb{R}^{d_h \times d_c}$。查询向量 $\mathbf{q}_{t,i}^C$ 与历史第 $j$ 步内容键 $\mathbf{k}_{j,i}^C$ 的内积满足矩阵结合律：

    $$
    (\mathbf{q}_{t,i}^C)^\top \mathbf{k}_{j,i}^C = (\mathbf{q}_{t,i}^C)^\top \left(\mathbf{W}_i^{UK} \mathbf{c}_j^{KV}\right) = \underbrace{\left((\mathbf{W}_i^{UK})^\top \mathbf{q}_{t,i}^C\right)^\top}_{\tilde{\mathbf{q}}_{t,i} \in \mathbb{R}^{d_c}} \mathbf{c}_j^{KV}
    $$

    即直接将 $\mathbf{W}_i^{UK}$ 吸收到查询侧投影中，注意力得分直接在低维潜空间 $\mathbb{R}^{d_c}$ 中对缓存向量 $\mathbf{c}_j^{KV}$ 计算！同理，加权求和阶段先对缓存潜在向量加权 $\mathbf{o}_{t,i}^{\mathrm{latent}} = \sum_{j} a_{t,j}^{(i)} \mathbf{c}_j^{KV} \in \mathbb{R}^{d_c}$，再将 $\mathbf{W}_i^{UV}$ 吸收进最终输出投影 $\mathbf{W}_i^O$（合并为 $\tilde{\mathbf{W}}_i^O = \mathbf{W}_i^O \mathbf{W}_i^{UV}$），**整个解码过程彻底无需实例化任何高维 K 或 V 矩阵**！

    **2. 为什么标准 RoPE 会破坏矩阵吸收？**
    若直接对解压后的 $\mathbf{k}_{j,i}^C$ 施加旋转位置编码 $\mathbf{R}_j$，内积变为：

    $$
    (\mathbf{R}_t \mathbf{q}_{t,i}^C)^\top (\mathbf{R}_j \mathbf{W}_i^{UK} \mathbf{c}_j^{KV}) = (\mathbf{q}_{t,i}^C)^\top \mathbf{R}_{j-t} \mathbf{W}_i^{UK} \mathbf{c}_j^{KV}
    $$

    由于位置旋转矩阵 $\mathbf{R}_{j-t}$ 依赖于相对位置 $(j - t)$ 且与 $\mathbf{W}_i^{UK}$ **不可交换**，无法提前离线把 $\mathbf{W}_i^{UK}$ 合并到查询权重中！

    **3. 解耦 RoPE（Decoupled RoPE）解决方案**：
    将每个头拆分为**不加 RoPE 的内容子向量**（维度 $d_h^C$）与**专门承载 RoPE 的位置子向量**（维度 $d_h^R$，如 $64$），并令所有头共享同一个旋转键 $\mathbf{k}_t^R = \operatorname{RoPE}(\mathbf{W}^{KR}\mathbf{h}_t) \in \mathbb{R}^{d_h^R}$：

    $$
    \mathbf{q}_{t,i} = [\mathbf{q}_{t,i}^C \; \| \; \mathbf{q}_{t,i}^R], \qquad \mathbf{k}_{j,i} = [\mathbf{k}_{j,i}^C \; \| \; \mathbf{k}_j^R]
    $$

    点积自然分裂为可吸收项与轻量旋转项之和：

    $$
    \mathbf{q}_{t,i}^\top \mathbf{k}_{j,i} = \underbrace{\tilde{\mathbf{q}}_{t,i}^\top \mathbf{c}_j^{KV}}_{\text{矩阵吸收}} + \underbrace{(\mathbf{q}_{t,i}^R)^\top \mathbf{k}_j^R}_{\text{共享 RoPE}}
    $$

    最终每层每 token 的 KV Cache 总量仅为 $(d_c + d_h^R)$（DeepSeek-V3 中 $512 + 64 = 576$，等效仅 $2.25$ 个 GQA 头却拥有 $128$ 个头的完整表达力！）。

### 2. FlashAttention：在线 Softmax 分块与 HBM IO 复杂度证明

标准注意力计算 $\mathbf{S} = \mathbf{Q}\mathbf{K}^\top / \sqrt{d} \to \mathbf{P} = \operatorname{softmax}(\mathbf{S}) \to \mathbf{O} = \mathbf{P}\mathbf{V}$ 必须在显存（HBM）中反复读写形状为 $S \times S$ 的中间矩阵 $\mathbf{S}$ 和 $\mathbf{P}$，导致 HBM 访存量高达 $\Theta(S d + S^2)$，且显存随序列长二次方溢出。

**FlashAttention** 将 $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ 切分为可装入 GPU 片上高速缓存（SRAM，容量 $M$，带宽比 HBM 高 $10\times$ 以上）的小块，利用 **Online Softmax（在线分块 Softmax）**在单次扫描中融合所有算子，**从不向 HBM 写回任何 $S \times S$ 矩阵**！

??? note "推导：分块 Online Softmax 精确重缩放递推与 IO 复杂度"
    对某一行 Query 块 $\mathbf{Q}_i \in \mathbb{R}^{B_r \times d}$，依次流式加载 Key/Value 块 $(\mathbf{K}_j, \mathbf{V}_j) \in \mathbb{R}^{B_c \times d}$。设截至第 $j-1$ 块已累计的行最大值为 $\mathbf{m}_{\mathrm{old}}$、指数分母和为 $\boldsymbol{\ell}_{\mathrm{old}}$、未最终归一化的分子（或已归一化输出）为 $\mathbf{O}_{\mathrm{old}}$。

    读入新块计算局部打分 $\mathbf{S}_{ij} = \mathbf{Q}_i \mathbf{K}_j^\top / \sqrt{d}$ 后：

    1. 计算当前块局部最大值 $\tilde{\mathbf{m}} = \operatorname{rowmax}(\mathbf{S}_{ij})$，更新全局最大值：

    $$
    \mathbf{m}_{\mathrm{new}} = \max(\mathbf{m}_{\mathrm{old}}, \tilde{\mathbf{m}})
    $$

    2. 计算局部指数 $\tilde{\mathbf{P}}_{ij} = \exp(\mathbf{S}_{ij} - \tilde{\mathbf{m}})$ 与局部和 $\tilde{\boldsymbol{\ell}} = \operatorname{rowsum}(\tilde{\mathbf{P}}_{ij})$，按最大值漂移量精确重缩放旧统计量：

    $$
    \boldsymbol{\ell}_{\mathrm{new}} = e^{\mathbf{m}_{\mathrm{old}} - \mathbf{m}_{\mathrm{new}}} \boldsymbol{\ell}_{\mathrm{old}} + e^{\tilde{\mathbf{m}} - \mathbf{m}_{\mathrm{new}}} \tilde{\boldsymbol{\ell}}
    $$

    3. 同步重缩放输出累加器 $\mathbf{O}$：

    $$
    \mathbf{O}_{\mathrm{new}} = \operatorname{diag}(\boldsymbol{\ell}_{\mathrm{new}})^{-1} \left( \operatorname{diag}(e^{\mathbf{m}_{\mathrm{old}} - \mathbf{m}_{\mathrm{new}}} \boldsymbol{\ell}_{\mathrm{old}}) \mathbf{O}_{\mathrm{old}} + \operatorname{diag}(e^{\tilde{\mathbf{m}} - \mathbf{m}_{\mathrm{new}}}) \tilde{\mathbf{P}}_{ij} \mathbf{V}_j \right)
    $$

    所有块遍历完毕时，$\mathbf{O}$ 在数学上与标准全矩阵 Softmax Attention **完全精确等价**（无任何近似！）。

    **HBM IO 复杂度核算**：令块大小 $B_c = \Theta(M / d)$，$B_r = \Theta(\min(M / d, d))$。外层遍历 $\frac{S}{B_c}$ 个 KV 块，内层遍历 $\frac{S}{B_r}$ 个 Q 块，每个 Q 块读写 $\mathcal{O}(B_r d)$，故总 HBM 访存量为：

    $$
    \mathrm{IO}_{\mathrm{Flash}} = \Theta\!\left( \frac{S}{B_c} \cdot S d \right) = \Theta\!\left( \frac{S^2 d^2}{M} \right)
    $$

    由于 $d \ll \sqrt{M}$（例如 $d=64, M \approx 100\text{ KB}$），$\frac{d^2}{M} \ll 1$，HBM 访存量降低近一个数量级，且额外显存从 $\mathcal{O}(S^2)$ 暴降至 $\mathcal{O}(S)$（反向传播仅存储行归一化因子 $\log\boldsymbol{\ell} + \mathbf{m}$，在 SRAM 中重算局部 $\mathbf{P}_{ij}$）。

## 底层算子级 PyTorch 实现

=== "分块 Online-Softmax FlashAttention 前向验证"

    ```python
    import math
    import torch
    import torch.nn.functional as F


    def tiled_flash_attention_forward(
        Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, block_r: int = 16, block_c: int = 16
    ) -> torch.Tensor:
        """
        教学级分块 Online Softmax 实现（演示 FlashAttention 零 SxS 显存物化原理）
        输入 Q, K, V 形状均为 (B, H, S, d)
        """
        B, H, S, d = Q.shape
        scale = 1.0 / math.sqrt(d)
        O = torch.zeros_like(Q)
        l = torch.zeros((B, H, S, 1), device=Q.device, dtype=Q.dtype)
        m = torch.full((B, H, S, 1), float("-inf"), device=Q.device, dtype=Q.dtype)

        # FlashAttention-2 循环序：外层分块 Q（常驻片上），内层流式扫描 K/V 块
        for i in range(0, S, block_r):
            q_end = min(i + block_r, S)
            Qi = Q[:, :, i:q_end, :]
            Oi = O[:, :, i:q_end, :]
            li = l[:, :, i:q_end, :]
            mi = m[:, :, i:q_end, :]

            for j in range(0, S, block_c):
                k_end = min(j + block_c, S)
                Kj = K[:, :, j:k_end, :]
                Vj = V[:, :, j:k_end, :]

                Sij = (Qi @ Kj.transpose(-2, -1)) * scale
                m_tilde = Sij.max(dim=-1, keepdim=True).values
                m_new = torch.maximum(mi, m_tilde)

                alpha = torch.exp(mi - m_new)
                beta = torch.exp(m_tilde - m_new)
                P_tilde = torch.exp(Sij - m_tilde)

                l_new = alpha * li + beta * P_tilde.sum(dim=-1, keepdim=True)
                Oi = (alpha * li * Oi + beta * (P_tilde @ Vj)) / l_new
                mi, li = m_new, l_new

            O[:, :, i:q_end, :] = Oi
        return O


    if __name__ == "__main__":
        Q, K, V = [torch.randn(2, 4, 64, 32) for _ in range(3)]
        out_flash = tiled_flash_attention_forward(Q, K, V, block_r=16, block_c=16)
        out_ref = F.softmax((Q @ K.transpose(-2, -1)) / math.sqrt(32), dim=-1) @ V
        print(f"Max abs diff vs standard attention: {(out_flash - out_ref).abs().max().item():.2e}")
    ```

=== "MLA（低秩压缩 + 解耦 RoPE + 推理矩阵吸收）"

    ```python
    import math
    import torch
    import torch.nn as nn
    import torch.nn.functional as F


    class MultiHeadLatentAttention(nn.Module):
        """DeepSeek MLA 核心算子：低秩 KV 潜在缓存 + 解耦 RoPE + 推理期矩阵吸收"""

        def __init__(self, d_model: int = 512, n_heads: int = 8, d_c: int = 64, d_r: int = 32) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.d_h = d_model // n_heads
            self.d_c = d_c
            self.d_r = d_r

            # Query 内容投影与解耦 RoPE 投影
            self.W_q_c = nn.Linear(d_model, n_heads * self.d_h, bias=False)
            self.W_q_r = nn.Linear(d_model, n_heads * d_r, bias=False)
            # KV 联合低秩下投影 -> 仅缓存 c_kv (d_c) 与共享 k_r (d_r)
            self.W_dkv = nn.Linear(d_model, d_c, bias=False)
            self.W_kr = nn.Linear(d_model, d_r, bias=False)
            # KV 上投影（推理期被吸收，不显式解压缓存）
            self.W_uk = nn.Linear(d_c, n_heads * self.d_h, bias=False)
            self.W_uv = nn.Linear(d_c, n_heads * self.d_h, bias=False)
            self.W_o = nn.Linear(n_heads * self.d_h, d_model, bias=False)

        def decode_step_absorbed(
            self, h_t: torch.Tensor, c_kv_cache: torch.Tensor, k_r_cache: torch.Tensor
        ) -> torch.Tensor:
            """
            矩阵吸收推理路径：仅读取低维缓存 c_kv_cache (B, S, d_c) 与 k_r_cache (B, S, d_r)
            注：此处省略 RoPE 旋转算子调用以突出矩阵吸收张量流
            """
            B = h_t.size(0)
            q_c = self.W_q_c(h_t).view(B, self.n_heads, self.d_h)   # (B, H, d_h)
            q_r = self.W_q_r(h_t).view(B, self.n_heads, self.d_r)   # (B, H, d_r)

            # 1. 将 W_uk 吸收到查询侧: (B, H, d_h) x (H, d_h, d_c) -> (B, H, d_c)
            W_uk = self.W_uk.weight.view(self.n_heads, self.d_h, self.d_c)
            q_absorbed = torch.einsum("bhd,hdc->bhc", q_c, W_uk)

            # 2. 在低维潜空间直接打分 + 解耦 RoPE 打分
            score_c = torch.einsum("bhc,bsc->bhs", q_absorbed, c_kv_cache)
            score_r = torch.einsum("bhr,bsr->bhs", q_r, k_r_cache)
            attn = F.softmax((score_c + score_r) / math.sqrt(self.d_h + self.d_r), dim=-1)

            # 3. 先加权潜向量，再将 W_uv 与 W_o 合并投影
            o_latent = torch.einsum("bhs,bsc->bhc", attn, c_kv_cache)
            W_uv = self.W_uv.weight.view(self.n_heads, self.d_h, self.d_c)
            o_heads = torch.einsum("bhc,hdc->bhd", o_latent, W_uv).reshape(B, 1, -1)
            return self.W_o(o_heads)
    ```

## KV Cache 压缩架构横向对比

| 架构 | 每层每 Token 缓存元素数 | 相对 MHA 压缩比（以 $H=64, d_h=128$ 为例） | 推理算术强度 | 精度保持能力 |
| :--- | :--- | :---: | :---: | :--- |
| **MHA** | $2 H d_h$ | $1.0\times$（基准 $16384$） | 极低 | 基准 |
| **GQA**（$G=8$） | $2 G d_h$ | $8.0\times$（$2048$） | 中 | 极接近 MHA（LLaMA-3 / Qwen 主流） |
| **MQA**（$G=1$） | $2 d_h$ | $64.0\times$（$256$） | 高 | 长文本复杂推理略有掉点 |
| **MLA**（$d_c=512, d_r=64$） | $d_c + d_r$ | **$28.4\times$（$576$）** | **极高（矩阵吸收）** | **持平甚至略优于同参 MHA** |

## 工业推理失效模式与优化清单

!!! warning "典型失效模式与工程实践"
    1. **连续内存预分配导致的显存碎片浪费**：早期推理引擎为每条请求按 `max_seq_len` 静态预留连续 KV Cache，内部碎片浪费超 60%；现代引擎（vLLM）采用 **PagedAttention**，效仿操作系统虚拟内存将 KV Cache 切分为固定大小（如 16 tokens）的非连续物理页块，并支持跨请求共享系统提示词前缀（Prefix Caching）。
    2. **KV Cache 量化（FP8 / INT4）的通道离群值**：Key 矩阵中少数特定通道存在远高于均值的异常激活值（Outliers），直接按 token 量化会崩坏精度；必须采用 **Per-Channel（按特征维）量化 Key + Per-Token 量化 Value**，或配合 Hadamard 随机正交旋转（QuaRot）打散离群值。
    3. **MLA 训练与推理切换时的数值对齐**：MLA 的矩阵吸收仅适用于解码阶段（$L_q = 1$）；在长序列训练与 Prefill 阶段直接走标准低秩解压配合 FlashAttention 反而计算效率更高，切忌在 Prefill 时盲目做吸收导致 $\mathcal{O}(S^2 d_c)$ 算力膨胀。

- **扩展阅读**：Tri Dao et al., *FlashAttention* (NeurIPS 2022) & *FlashAttention-2* (ICLR 2024)；Joshua Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models* (EMNLP 2023)；DeepSeek-AI, *DeepSeek-V2* & *DeepSeek-V3 Technical Report* (2024)。

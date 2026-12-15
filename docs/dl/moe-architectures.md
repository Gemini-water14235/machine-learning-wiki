# 稀疏混合专家架构（MoE：路由机制、负载均衡与细粒度共享专家）

> 随着稠密大语言模型逼近算力与数据扩展边界，**稀疏混合专家（Sparse Mixture of Experts, MoE）**通过将 Transformer 中的稠密 FFN 替换为“条件激活的多个专家子网”，打破了**模型总参数容量**与**单 Token 推理算力（FLOPs）**的强耦合关系。

## 演进动机与瓶颈量化

在稠密 Transformer（Dense Model）中，总参数量 $\Phi$ 与单 Token 前向计算量严格满足 $\text{FLOPs/token} \approx 2\Phi$：想把知识容量从 70B 扩大到 670B，推理延迟与训练成本必须同步膨胀近 $10\times$。

**MoE 的核心思想是条件计算（Conditional Computation）**：在每一层放置 $N$ 个独立的 FFN 专家 $\{E_1, \dots, E_N\}$，由一个极轻量的门控路由网络（Router）根据当前 token 表示 $\mathbf{x} \in \mathbb{R}^d$ 动态挑选得分最高的 $K$ 个专家（$K \ll N$）进行加权计算：

$$
\mathbf{y} = \sum_{i \in \operatorname{TopK}(\mathbf{g}(\mathbf{x}))} g_i(\mathbf{x}) \, E_i(\mathbf{x})
$$

由此实现**容量按 $N$ 扩展，而激活算力仅随 $K$ 线性增长**（例如 DeepSeek-V3 总参数 671B，单 Token 仅激活 37B，推理算力接近 37B 稠密模型，知识密度却对标数千亿级）。

## 架构数据流与参数/激活量核算

现代 MoE 已从早期粗粒度 Top-1/Top-2 路由（Switch Transformer / Mixtral 8x7B）演进为 **共享专家 + 细粒度路由专家（DeepSeekMoE / Qwen-MoE）**：

```mermaid
flowchart LR
    X["输入 Token 隐藏态 x<br/>(B*L, d)"] --> Router["轻量 Router 线性层<br/>logits = x W_g -> (B*L, N_r)"]
    X --> Shared["共享专家 (N_s 个常驻激活)<br/>捕获跨领域通用语言知识"]

    Router --> BiasAdd["无辅助损失偏置选路<br/>TopK(sigmoid(logits) + b_i)"]
    BiasAdd --> Dispatch["Token 分发 (All-to-All EP)<br/>按激活专家分组"]
    Dispatch --> Exp1["细粒度专家 E_1 (d_ff/m)"]
    Dispatch --> Exp2["细粒度专家 E_k (d_ff/m)"]
    Dispatch --> ExpN["细粒度专家 E_{N_r} (d_ff/m)"]

    Exp1 --> Combine["按原始门控权重加权聚合<br/>sum_{i in TopK} g_i * E_i(x)"]
    Exp2 --> Combine
    ExpN --> Combine

    Shared --> FinalAdd(("+ 残差合并输出<br/>(B*L, d)"))
    Combine --> FinalAdd
```

### 细粒度分割的组合专业化红利与参数核算

设原始稠密 FFN 中间维度为 $d_{\mathrm{ff}}$，将每个大专家切分为 $m$ 个窄专家（中间维度 $d_{\mathrm{ff}} / m$），配置 $N_s$ 个常驻共享专家与 $N_r$ 个细粒度路由专家（每次激活 $K_r$ 个）：

- **总 FFN 参数量**：$3 d \cdot \frac{d_{\mathrm{ff}}}{m} \cdot (N_s + N_r)$；
- **单 Token 激活 FFN 参数量**：$3 d \cdot \frac{d_{\mathrm{ff}}}{m} \cdot (N_s + K_r)$；
- **组合专业化倍数**：以 $N=16, K=2$ 仅有 $\binom{16}{2} = 120$ 种专家组合，而细粒度切分 $m=4$ 变为 $N_r=64, K_r=8$ 时，在**完全相同的总参数量与激活 FLOPs 下**，可选专家组合数暴增至 $\binom{64}{8} \approx 4.4 \times 10^9$ 种！同时，共享专家承接标点、语法等高频共性知识，避免所有路由专家重复浪费参数去学习相同的基础特征。

## 关键数学机制推导

### 1. 路由坍缩（Routing Collapse）与 Switch 辅助负载均衡损失

如果不对路由器施加约束，MoE 训练初期会迅速陷入**“马太效应”正反馈环**：偶然获得略高初始分数的 1~2 个专家收到更多 token 梯度 $\to$ 拟合得比其他专家更快更好 $\to$ 路由器把几乎所有 token 都发给这 1~2 个专家 $\to$ 其余专家彻底“饿死”不更新，最终整层退化为小型稠密模型，同时在分布式 Expert Parallelism 下导致单卡显存/计算严重倾斜！

??? note "推导：Switch Transformer 辅助均衡损失 $\mathcal{L}_{\mathrm{aux}}$ 的极小值性质"
    在一个含 $T$ 个 token 的批次中，对第 $i$ 个专家（$i = 1, \dots, N$）定义两个统计量：

    - **实际派发占比**（离散不可导）：$f_i = \frac{1}{T} \sum_{t=1}^{T} \mathbb{I}\!\left[ i \in \operatorname{TopK}(\mathbf{p}_t) \right]$（注：若为 Top-$K$ 路由，则 $\sum_{i=1}^N f_i = K$；此处以 Top-1 归一化 $\sum_i f_i = 1$ 说明）；
    - **路由器分配给专家 $i$ 的平均概率**（连续可微）：$P_i = \frac{1}{T} \sum_{t=1}^{T} p_{t, i}$，满足 $\sum_{i=1}^{N} P_i = 1$。

    Switch Transformer 定义辅助负载均衡损失为两者的内积：

    $$
    \mathcal{L}_{\mathrm{aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i \cdot P_i
    $$

    其中 $\alpha$ 为平衡超参（常取 $10^{-2}$）。虽然 $f_i$ 本身不可导（视作常量系数），但对 $P_i$ 求导得 $\frac{\partial \mathcal{L}_{\mathrm{aux}}}{\partial P_i} = \alpha N f_i$——**当前负载越重的专家（$f_i$ 越大），受到的惩罚梯度越强**，迫使路由器把概率质量挪向冷门专家！

    当路由器达到理想均衡状态且两者一致时（$f_i = P_i$），由柯西-施瓦茨不等式：

    $$
    \sum_{i=1}^{N} P_i^2 \ge \frac{1}{N}\left(\sum_{i=1}^{N} P_i\right)^2 = \frac{1}{N} \implies \mathcal{L}_{\mathrm{aux}} = \alpha N \sum_{i=1}^N P_i^2 \ge \alpha
    $$

    当且仅当所有专家完全均衡 $f_i = P_i = \frac{1}{N}$ 时取得唯一全局最小值 $\alpha$。

### 2. 无辅助损失负载均衡（Auxiliary-Loss-Free, DeepSeek-V3）与 Router Z-Loss

尽管 $\mathcal{L}_{\mathrm{aux}}$ 能防止路由坍缩，但它本质上在损失函数中引入了与语言建模目标相互冲突的干扰梯度：$\alpha$ 太大则迫使路由器为了凑均衡把无关 token 乱塞给错误专家（掉精度），$\alpha$ 太小则依然负载不均。

**无辅助损失负载均衡（Loss-Free Balancing）**通过极简的闭环控制彻底解耦了“均衡约束”与“梯度优化”：

1. 为每个路由专家维护一个**不参与反向传播的动态偏置标量** $b_i$；
2. **仅在 Top-$K$ 选路时加入偏置**，而加权聚合系数依然使用原始无偏亲和度 $s_{t,i} = \sigma(\mathbf{x}_t^\top \mathbf{e}_i)$：

$$
g'_{t,i} = \begin{cases}
s_{t,i}, & i \in \operatorname{TopK}\!\left(\{s_{t,j} + b_j\}_{j=1}^{N_r},\; K_r\right) \\
0, & \text{否则}
\end{cases}
$$

3. 每步前向统计各专家实际接收 token 数 $c_i$ 与理想均值 $\bar{c} = \frac{T K_r}{N_r}$ 的偏差，直接按符号更新偏置（类似 PI 控制器）：

$$
b_i \leftarrow b_i + \gamma \cdot \operatorname{sign}(\bar{c} - c_i)
$$

过载专家的 $b_i$ 降低、欠载专家的 $b_i$ 升高，**零辅助梯度污染**即实现近乎完美的全局负载均衡！此外，工业界常辅以极小权重的 **Router Z-Loss** $\mathcal{L}_z = \frac{1}{T}\sum_{t=1}^T \left(\log \sum_{i=1}^{N_r} e^{z_{t,i}}\right)^2$ 防止门控 logits 数值漂移引起 BF16 溢出。

## 底层算子级 PyTorch 实现（共享 + 细粒度路由 + 双模式负载均衡）

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class ExpertSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_hidden: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_hidden, bias=False)
        self.w_up = nn.Linear(d_model, d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class FineGrainedMoE(nn.Module):
    """
    DeepSeekMoE 风格核心层：
    - 常驻共享专家 (n_shared) + 细粒度路由专家 (n_routed, top_k)
    - 同时演示 Switch 辅助损失与 Loss-Free 动态偏置负载均衡
    """

    def __init__(
        self,
        d_model: int = 256,
        d_expert: int = 128,
        n_shared: int = 1,
        n_routed: int = 8,
        top_k: int = 2,
        bias_update_rate: float = 1e-3,
    ) -> None:
        super().__init__()
        self.n_routed = n_routed
        self.top_k = top_k
        self.bias_update_rate = bias_update_rate

        self.shared_experts = nn.ModuleList([ExpertSwiGLU(d_model, d_expert) for _ in range(n_shared)])
        self.routed_experts = nn.ModuleList([ExpertSwiGLU(d_model, d_expert) for _ in range(n_routed)])
        self.router = nn.Linear(d_model, n_routed, bias=False)
        # 无辅助损失均衡偏置（不参与梯度反向传播）
        self.register_buffer("expert_bias", torch.zeros(n_routed))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        x_flat = x.reshape(-1, D)                                 # (T, D)
        T = x_flat.size(0)

        # 1. 共享专家常驻分支
        shared_out = sum(exp(x_flat) for exp in self.shared_experts)

        # 2. 路由打分：选路用 scores + expert_bias，加权用原始 scores
        logits = self.router(x_flat)                              # (T, N_r)
        scores = torch.sigmoid(logits)                            # DeepSeek-V3 Sigmoid 亲和度
        routing_scores = scores + self.expert_bias.unsqueeze(0)
        topk_idx = torch.topk(routing_scores, k=self.top_k, dim=-1).indices  # (T, K)

        topk_weights = scores.gather(dim=-1, index=topk_idx)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-12)

        # 3. 按专家分组执行稀疏计算（生产环境使用 Grouped GEMM / Megablocks 优化）
        routed_out = torch.zeros_like(x_flat)
        counts = torch.zeros(self.n_routed, device=x.device)
        for expert_id, expert in enumerate(self.routed_experts):
            token_mask, slot_idx = torch.where(topk_idx == expert_id)
            counts[expert_id] = token_mask.numel()
            if token_mask.numel() == 0:
                continue
            y_e = expert(x_flat[token_mask])
            w_e = topk_weights[token_mask, slot_idx].unsqueeze(-1)
            routed_out.index_add_(0, token_mask, y_e * w_e)

        # 4. 计算参考辅助损失（Switch 风格）并更新 Loss-Free 动态偏置
        probs = F.softmax(logits, dim=-1)
        f_i = counts / (T * self.top_k)
        P_i = probs.mean(dim=0)
        aux_loss = self.n_routed * torch.sum(f_i * P_i)

        if self.training:
            with torch.no_grad():
                target_load = (T * self.top_k) / self.n_routed
                self.expert_bias += self.bias_update_rate * torch.sign(target_load - counts)

        out = (shared_out + routed_out).view(B, L, D)
        return out, aux_loss


if __name__ == "__main__":
    moe = FineGrainedMoE(d_model=256, d_expert=128, n_shared=1, n_routed=8, top_k=2)
    y, aux = moe(torch.randn(2, 32, 256))
    print(f"MoE out: {tuple(y.shape)} | aux_loss: {aux.item():.4f} | bias: {moe.expert_bias.tolist()}")
```

## 主流 MoE 架构演化对比

| 代表模型 | 总参数 / 激活参数 | 专家粒度（$N_s + N_r$, Top-$K$） | 负载均衡机制 | 关键工程特征 |
| :--- | :---: | :---: | :--- | :--- |
| **Switch Transformer** | 1.6T / ~1.5B | 粗粒度（$0 + 128$, Top-1） | Switch 辅助损失 + Capacity Factor | 首次验证 Top-1 可行性，存在 Token Dropping |
| **Mixtral 8x7B** | 46.7B / 12.9B | 粗粒度（$0 + 8$, Top-2） | 辅助均衡损失（Dropless） | 开源社区首个成熟工业 MoE 基座 |
| **Qwen2.5-MoE** | 14.3B / 2.7B | 细粒度 + 共享（$4 + 60$, Top-4） | 辅助均衡损失 | 共享专家承接通用语义，激活比仅 19% |
| **DeepSeek-V3** | 671B / 37B | 极细粒度 + 共享（$1 + 256$, Top-8） | **Loss-Free 动态偏置 + 极小序列级均衡** | 节点受限路由（限跨至多 4 节点）压缩 All-to-All 通信 |

## 工业训练与部署失效模式

!!! warning "典型失效模式与排查清单"
    1. **Expert Parallelism（EP）跨节点 All-to-All 通信瓶颈**：当 256 个专家分散在数十个 GPU 节点上时，若一个 token 选出的 8 个专家落在 8 个不同节点，跨机 RDMA 网络延迟会严重拖垮 GPU 利用率；DeepSeek-V3 通过**节点受限路由（Node-Limited Routing）**强制每个 token 最多路由到 $M=4$ 个物理节点，并重叠双微批次（DualPipe）计算与通信。
    2. **Token Dropping（容量溢出丢弃）损伤长尾推理**：在静态张量形状框架中设置过小的 `capacity_factor`（如 `1.0`）会直接丢弃热门专家超额 token 的 FFN 计算（退化为纯残差透传），在推理与代码任务上严重掉点；现代框架普遍改用 **Dropless（无丢弃）动态 Grouped GEMM**。
    3. **小数据集微调（SFT）极易过拟合**：MoE 总参数量远超微调样本信息量，直接全参 SFT 容易破坏预训练路由分布；实践中常冻结 Router 参数、提高专家内部 Dropout 或仅对共享专家与注意力层微调。

- **扩展阅读**：William Fedus et al., *Switch Transformers* (JMLR 2022)；Damai Dai et al., *DeepSeekMoE: Towards Ultimate Expert Specialization* (ACL 2024)；Lean Wang et al., *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts* (2024)。

# 图神经网络架构（GCN / GAT / GraphSAGE / MPNN）

> 图像位于规则 2D 网格，文本位于 1D 序列，而分子结构、社交网络、金融交易图与知识图谱属于**非欧几里得图结构（Non-Euclidean Graph）**。本文从消息传递统一范式出发，深度推导 GCN 谱归一化、GATv2 动态注意力修正、深层过平滑谱机制及 1-WL 表达力边界。

## 演进动机与瓶颈量化

给定图 $\mathcal{G} = (\mathcal{V}, \mathcal{E})$，节点数 $N = |\mathcal{V}|$，边数 $E = |\mathcal{E}|$，节点特征矩阵 $\mathbf{H} \in \mathbb{R}^{N \times d}$，邻接矩阵 $\mathbf{A} \in \{0, 1\}^{N \times N}$：

1. **置换不变性与不规则邻域**：每个节点的度数 $\deg(i)$ 差异悬殊（社交网络中可跨越 $1$ 到 $10^6$），节点也没有固定顺序，因此网络必须满足**置换等变性** $f(\mathbf{P}\mathbf{A}\mathbf{P}^\top, \mathbf{P}\mathbf{H}) = \mathbf{P} f(\mathbf{A}, \mathbf{H})$。
2. **未归一化聚合的范数爆炸**：若直接按 $\mathbf{H}^{(l+1)} = \sigma(\mathbf{A}\mathbf{H}^{(l)}\mathbf{W})$ 聚合，大度节点的特征幅度会以 $\deg(i)^L$ 指数级膨胀，彻底淹没低度节点梯度。
3. **稠密邻接矩阵的 $\mathcal{O}(N^2)$ 显存墙**：百万节点图若存稠密 $\mathbf{A}$ 需数 TB 显存，工业 GNN 一律采用稀疏 **COO 边表** `edge_index` 形状 `(2, |E|)`，将单层计算压至 $\mathcal{O}(|E| d + |V| d^2)$。

## 统一 MPNN 数据流与稀疏复杂度核算

几乎所有空域图神经网络都可归入 Gilmer 等人提出的 **消息传递神经网络（MPNN）** 范式：

```mermaid
flowchart LR
    subgraph Input["稀疏图输入"]
        H["节点特征 H<br/>(N, d_in)"]
        EI["COO 边表 edge_index<br/>(2, E): (src, dst)"]
    end

    H --> MSG["1. Message 消息构造<br/>m_{j->i} = phi(h_i, h_j, e_{ij})<br/>张量形状: (E, d_out)"]
    EI --> MSG
    MSG --> AGG["2. Aggregate 置换不变聚合<br/>scatter_add / mean / max<br/>按 dst 聚合 -> (N, d_out)"]
    AGG --> UPD["3. Update 状态更新<br/>h_i' = psi(h_i, agg_i)<br/>残差 + Norm -> (N, d_out)"]
    UPD --> OUT["节点级预测 (N, K)<br/>或 Readout 图级预测 (1, K)"]
```

- **单层时间复杂度**：消息投影 $\mathcal{O}(N d_{\mathrm{in}} d_{\mathrm{out}})$ + 边上注意力/加权聚合 $\mathcal{O}(E d_{\mathrm{out}})$；
- **单层显存开销**：特征与边消息约 $\mathcal{O}(N d_{\mathrm{out}} + E H)$（$H$ 为 GAT 注意力头数）。

## 关键数学机制推导

### 1. GCN：从谱图拉普拉斯到重归一化技巧

定义对称归一化图拉普拉斯矩阵 $\mathbf{L}_{\mathrm{sym}} = \mathbf{I}_N - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^\top$，其特征值严格落在 $[0, 2]$ 区间。

??? note "推导：从谱卷积一阶切比雪夫近似到 GCN 传播方程"
    在图傅里叶域中，滤波器 $g_{\boldsymbol{\theta}}$ 作用于信号 $\mathbf{x}$ 为 $\mathbf{U} g_{\boldsymbol{\theta}}(\boldsymbol{\Lambda})\mathbf{U}^\top \mathbf{x}$。直接特征分解耗费 $\mathcal{O}(N^3)$；ChebNet 用 $K$ 阶切比雪夫多项式近似 $g_{\boldsymbol{\theta}}(\boldsymbol{\Lambda}) \approx \sum_{k=0}^{K}\theta_k T_k(\tilde{\boldsymbol{\Lambda}})$（其中 $\tilde{\boldsymbol{\Lambda}} = \frac{2}{\lambda_{\max}}\boldsymbol{\Lambda} - \mathbf{I}$）。

    Kipf & Welling 在 **GCN** 中取 $K=1$ 且近似 $\lambda_{\max} \approx 2$，得：

    $$
    g_{\boldsymbol{\theta}} * \mathbf{x} \approx \theta_0 \mathbf{x} + \theta_1 (\mathbf{L}_{\mathrm{sym}} - \mathbf{I}_N)\mathbf{x} = \theta_0 \mathbf{x} - \theta_1 \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}\mathbf{x}
    $$

    进一步约束共享参数 $\theta = \theta_0 = -\theta_1$ 以防过拟合，得到 $\theta(\mathbf{I}_N + \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2})\mathbf{x}$。但矩阵 $\mathbf{I}_N + \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$ 的特征值范围在 $[0, 2]$，多层连乘仍会导致梯度爆炸。为此引入**重归一化技巧（Renormalization Trick）**：添加自环 $\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}_N$ 与对应度矩阵 $\tilde{\mathbf{D}}_{ii} = \sum_j \tilde{A}_{ij}$，定义传播矩阵：

    $$
    \tilde{\mathbf{P}} = \tilde{\mathbf{D}}^{-1/2} \tilde{\mathbf{A}} \tilde{\mathbf{D}}^{-1/2}, \qquad \mathbf{H}^{(l+1)} = \sigma\!\left(\tilde{\mathbf{P}}\mathbf{H}^{(l)}\mathbf{W}^{(l)}\right)
    $$

    其逐节点形式清晰地体现了“按两端度平方根对称抑制大度枢纽节点”的思想：

    $$
    \mathbf{h}_i^{(l+1)} = \sigma\!\left( \sum_{j \in \mathcal{N}(i) \cup \{i\}} \frac{1}{\sqrt{(\deg(i)+1)(\deg(j)+1)}} \mathbf{W}^{(l)\top} \mathbf{h}_j^{(l)} \right)
    $$

### 2. GAT vs GATv2：静态注意力缺陷严格证明

GCN 的边权重完全由图拓扑度数固定，无法根据节点特征动态区分重要邻居。**GAT（Graph Attention Networks）**对每条边 $(j \to i)$ 引入可学习的注意力权重，但 Brody 等人（ICLR 2022）证明原始 GAT 存在严重表达缺陷：

??? note "推导：为何原始 GAT 只能计算“静态注意力”，而 GATv2 恢复动态注意力？"
    原始 GAT 将注意力向量 $\mathbf{a} = [\mathbf{a}_1 \| \mathbf{a}_2]$ 拼接作用于连续两次线性变换上：

    $$
    e_{\mathrm{GAT}}(i, j) = \operatorname{LeakyReLU}\!\left( \mathbf{a}_1^\top \mathbf{W}\mathbf{h}_i + \mathbf{a}_2^\top \mathbf{W}\mathbf{h}_j \right)
    $$

    由于 $\operatorname{LeakyReLU}$ 是严格单调递增函数，对任意查询节点 $i$，使 $e_{\mathrm{GAT}}(i, j)$ 最大的邻居索引为：

    $$
    \arg\max_{j \in \mathcal{N}(i)} e_{\mathrm{GAT}}(i, j) = \arg\max_{j \in \mathcal{N}(i)} \left( \underbrace{\mathbf{a}_1^\top \mathbf{W}\mathbf{h}_i}_{\text{与 } j \text{ 无关的常数}} + \mathbf{a}_2^\top \mathbf{W}\mathbf{h}_j \right) = \arg\max_{j \in \mathcal{N}(i)} \left(\mathbf{a}_2^\top \mathbf{W}\mathbf{h}_j\right)
    $$

    **结论**：无论中心节点 $\mathbf{h}_i$ 是什么，所有邻居的相对重要性排序完全固定（Static Attention）！

    **GATv2** 只需交换非线性激活与向量点乘的顺序，将 $\mathbf{a}^\top$ 移至 `LeakyReLU` 外部：

    $$
    e_{\mathrm{GATv2}}(i, j) = \mathbf{a}^\top \operatorname{LeakyReLU}\!\left( \mathbf{W}_l \mathbf{h}_i + \mathbf{W}_r \mathbf{h}_j \right)
    $$

    这等价于一个作用于 $[\mathbf{h}_i \| \mathbf{h}_j]$ 的两层 MLP，由通用逼近定理保证能够为不同查询节点 $i$ 产生任意动态的邻居排序（Dynamic Attention），且几乎不增加参数量与耗时。

### 3. GraphSAGE 归纳采样、过平滑谱证明与 1-WL 表达力上限

- **GraphSAGE（归纳式大规模图学习）**：GCN 需要整张图拉普拉斯矩阵，难以泛化至未见新节点。GraphSAGE 改为对每个节点固定采样 $S_l$ 个邻居（避免大度节点 $k$-hop 指数爆炸），并显式将自身表示与聚合结果拼接：$\mathbf{h}_i^{(l+1)} = \sigma\!\left(\mathbf{W} [\mathbf{h}_i^{(l)} \| \operatorname{AGG}(\{\mathbf{h}_j^{(l)}\})]\right)$。
- **深层过平滑（Over-smoothing）谱分析**：对称传播阵 $\tilde{\mathbf{P}}$ 的特征值满足 $-1 < \lambda_N \le \dots \le \lambda_2 < \lambda_1 = 1$（连通非二分图），最大特征值 $1$ 对应唯一特征向量 $\mathbf{v}_1 = \tilde{\mathbf{D}}^{1/2}\mathbf{1}$。随着层数 $L \to \infty$，高频成分按 $|\lambda_k|^L \to 0$ 指数衰减，图信号的 **Dirichlet 能量** $E(\mathbf{H}) = \operatorname{tr}(\mathbf{H}^\top \tilde{\mathbf{L}}_{\mathrm{sym}} \mathbf{H}) \to 0$，所有节点特征坍缩至同一直线 $\tilde{\mathbf{D}}^{1/2}\mathbf{1}$，彻底丧失分类区分度！
- **1-WL 图同构测试边界（GIN）**：标准消息传递 GNN 的图结构区分能力至多等价于一阶 **Weisfeiler-Lehman（1-WL）** 测试；且均值（Mean）与最大（Max）聚合均无法区分多重集（例如 `{A, B}` 与 `{A, A, B, B}` 均值相同），唯有**求和聚合（Sum）+ MLP**（如 **GIN**）能达到 1-WL 理论上限。

## 底层算子级 PyTorch 实现（零外部图库依赖的稀疏 GCN 与 GATv2）

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


def edge_softmax(scores: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """按目标节点 dst 对稀疏边打分 (E, H) 执行数值稳定的分组 Softmax"""
    E, H = scores.shape
    max_per_dst = torch.full((num_nodes, H), float("-inf"), device=scores.device, dtype=scores.dtype)
    max_per_dst.scatter_reduce_(0, dst.unsqueeze(1).expand(E, H), scores, reduce="amax", include_self=True)
    exp_scores = torch.exp(scores - max_per_dst[dst])
    sum_exp = torch.zeros((num_nodes, H), device=scores.device, dtype=scores.dtype)
    sum_exp.index_add_(0, dst, exp_scores)
    return exp_scores / (sum_exp[dst] + 1e-12)


class SparseGCNConv(nn.Module):
    """基于稀疏 COO 边表的 GCN 重归一化卷积层"""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        # 添加自环
        loops = torch.arange(N, device=x.device).unsqueeze(0).repeat(2, 1)
        ei = torch.cat([edge_index, loops], dim=1)
        src, dst = ei[0], ei[1]

        deg = torch.zeros(N, device=x.device, dtype=x.dtype)
        deg.index_add_(0, dst, torch.ones(dst.size(0), device=x.device, dtype=x.dtype))
        deg_inv_sqrt = deg.clamp(min=1.0).pow(-0.5)
        edge_weight = deg_inv_sqrt[src] * deg_inv_sqrt[dst]  # (E + N,)

        h = self.lin(x)                                      # (N, out_dim)
        out = torch.zeros_like(h)
        out.index_add_(0, dst, h[src] * edge_weight.unsqueeze(1))
        return out + self.bias


class SparseGATv2Conv(nn.Module):
    """多头动态图注意力层（GATv2）：a^T LeakyReLU(W_l h_i + W_r h_j)"""

    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, negative_slope: float = 0.2) -> None:
        super().__init__()
        assert out_dim % heads == 0
        self.heads = heads
        self.d_head = out_dim // heads
        self.W_l = nn.Linear(in_dim, out_dim, bias=False)
        self.W_r = nn.Linear(in_dim, out_dim, bias=False)
        self.attn = nn.Parameter(torch.empty(heads, self.d_head))
        nn.init.xavier_uniform_(self.attn)
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        loops = torch.arange(N, device=x.device).unsqueeze(0).repeat(2, 1)
        ei = torch.cat([edge_index, loops], dim=1)
        src, dst = ei[0], ei[1]

        h_l = self.W_l(x).view(N, self.heads, self.d_head)   # 目标中心节点投影
        h_r = self.W_r(x).view(N, self.heads, self.d_head)   # 源邻居节点投影

        e_feat = F.leaky_relu(h_l[dst] + h_r[src], negative_slope=self.negative_slope)
        scores = (e_feat * self.attn.unsqueeze(0)).sum(dim=-1)  # (E', H)
        alpha = edge_softmax(scores, dst, N)                    # (E', H)

        msg = h_r[src] * alpha.unsqueeze(-1)                    # (E', H, d_head)
        out = torch.zeros((N, self.heads, self.d_head), device=x.device, dtype=x.dtype)
        out.index_add_(0, dst, msg)
        return out.reshape(N, self.heads * self.d_head)


if __name__ == "__main__":
    x = torch.randn(6, 16)
    edges = torch.tensor([[0, 1, 1, 2, 3, 4], [1, 0, 2, 3, 4, 5]], dtype=torch.long)
    print("SparseGCNConv out  :", tuple(SparseGCNConv(16, 32)(x, edges).shape))
    print("SparseGATv2Conv out:", tuple(SparseGATv2Conv(16, 32, heads=4)(x, edges).shape))
```

## 主流 GNN 架构横向对比

| 架构 | 聚合权重来源 | 归纳学习（新节点） | 多重集表达力 | 典型适用场景 |
| :--- | :--- | :---: | :---: | :--- |
| **GCN** | 固定对称度数归一化 | 弱（依赖全局归一化） | 低（平均平滑） | 强同配引用网络、中小规模半监督节点分类 |
| **GraphSAGE** | 邻居采样 + Mean / Pool / LSTM | **强** | 中 | 工业亿级动态图（风控/推荐系统实时推理） |
| **GATv2** | 动态节点对非线性注意力 | **强** | 中~高 | 异质邻域重要度差异显著的图（金融/知识图谱） |
| **GIN** | $(1+\epsilon)\mathbf{h}_i + \sum_{j}\mathbf{h}_j$ 后接 MLP | **强** | **1-WL 理论上限** | 分子性质预测、子图/整图分类 |

## 工业训练失效模式与治理对策

!!! warning "典型失效模式与排查清单"
    1. **堆叠 4 层以上性能暴跌（过平滑）**：普通 GCN 在 2~3 层通常达到最优；构建深层图网络必须引入**初始残差连接（Initial Residual，如 GCNII）** $\mathbf{H}^{(l+1)} = (1-\alpha)\tilde{\mathbf{P}}\mathbf{H}^{(l)} + \alpha \mathbf{H}^{(0)}$、PairNorm 或 DropEdge 随机丢边。
    2. **异配图（Heterophily，相连节点多为异类）上不如纯 MLP**：GCN 本质是低通滤波器，强行拉近相连节点表示；在异配图（如欺诈团伙与正常用户交互图）中必须分离中心节点与邻居表示（如 GraphSAGE 的拼接更新或显式保留负权重高通通道）。
    3. **过挤压（Over-squashing）与长程依赖失效**：树状瓶颈边使指数级增长的远距离节点信息被压缩进固定维向量中；工程上常结合**虚拟全局节点（Virtual Node）**或 **Graph Transformer（如 GraphGPS）** 注入全局注意力直连通道。

- **扩展阅读**：Thomas N. Kipf & Max Welling, *Semi-Supervised Classification with Graph Convolutional Networks* (ICLR 2017)；Shaked Brody et al., *How Attentive are Graph Attention Networks? (GATv2)* (ICLR 2022)；Keyulu Xu et al., *How Powerful are Graph Neural Networks? (GIN)* (ICLR 2019)。

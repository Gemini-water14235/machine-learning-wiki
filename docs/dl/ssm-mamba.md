# 状态空间模型与线性序列架构（HiPPO / S4 / Mamba）

> Transformer 的自注意力在长序列上受限于 $\mathcal{O}(L^2)$ 训练算力与随长度线性增长的 KV Cache；传统 RNN 虽拥有 $\mathcal{O}(1)$ 恒定推理状态，却无法沿时间维并行训练且难以记住长程上下文。**结构化状态空间模型（S4）与选择性状态空间模型（Mamba / S6）**在连续控制理论与现代 GPU 硬件并行算法之间架起桥梁，实现了**$\mathcal{O}(L)$ 线性并行训练 + $\mathcal{O}(1)$ 恒定显存推理**的双重突破。

## 演进动机与瓶颈量化

序列建模的“不可能三角”在过去十年一直制约着架构选型：

- **Transformer**：训练可全并行且具备完美的上下文精确检索（KV 显式保存全部历史），但训练计算量 $\mathcal{O}(L^2 d)$、推理 KV Cache $\mathcal{O}(L d)$，面对百万级长度 DNA 序列、长音频或超长文档成本高昂。
- **RNN / LSTM**：推理单步耗时与显存严格 $\mathcal{O}(1)$，但非线性递归 $\mathbf{h}_t = \tanh(\mathbf{W}\mathbf{h}_{t-1} + \mathbf{U}\mathbf{x}_t)$ 彻底锁死了时间维并行化，且随深度反向传播发生梯度衰减。
- **线性时不变 SSM（S4）的致命短板**：S4 通过去掉状态转移中的非线性、改用线性微分方程，实现了训练期 FFT 卷积并行与推理期 $\mathcal{O}(1)$ 递推的统一；但因为参数 $(\mathbf{A}, \mathbf{B}, \mathbf{C})$ **不随输入内容变化（LTI）**，它无法根据当前 token 动态决定“记住关键信息还是忽略无关噪声”，在选择性复制（Selective Copying）与上下文检索（Induction Heads）任务上显著弱于 Transformer。

**Mamba（S6）**通过引入**输入依赖的选择性参数 $(\Delta_t, \mathbf{B}_t, \mathbf{C}_t)$** 与 **硬件感知并行结合律扫描（Parallel Associative Scan）**攻克了这一瓶颈。

## 架构数据流与双模态核算

```mermaid
flowchart TB
    subgraph Dual["LTI SSM (S4) 的训练/推理双视图"]
        ODE["连续状态方程<br/>h'(t) = A h(t) + B x(t)<br/>y(t) = C h(t)"] --> ZOH["零阶保持离散化 (ZOH)<br/>A_bar = exp(Delta A)<br/>B_bar = (Delta A)^{-1}(A_bar - I) Delta B"]
        ZOH --> CONV["训练模式：全局因果卷积<br/>y = K_bar * x (FFT O(L log L))"]
        ZOH --> REC["推理模式：O(1) 状态递推<br/>h_t = A_bar h_{t-1} + B_bar x_t"]
    end

    subgraph Mamba["Mamba Block (选择性 S6 核心流)"]
        MX["X (B, L, D)"] --> Proj1["线性扩展 (B, L, E*D)<br/>+ 因果 Conv1d + SiLU"]
        MX --> Gate["门控残差分支<br/>Linear -> SiLU (B, L, E*D)"]
        Proj1 --> Sel["输入依赖动态投影<br/>Delta_t = softplus(W_d x_t)<br/>B_t, C_t = W_B x_t, W_C x_t"]
        Sel --> Scan["并行结合律前缀扫描 (S6)<br/>深度 O(log L), 总功 O(L*D*N)"]
        Scan --> Mul(("逐元素门控相乘"))
        Gate --> Mul
        Mul --> OutProj["输出投影 -> (B, L, D)"]
    end
```

### 复杂度与状态显存核算

设序列长 $L$、通道维 $D$（内部扩展维 $D_{\mathrm{in}} = E \cdot D$，常取 $E=2$）、单通道隐状态维 $N$（Mamba-1 常取 $N=16$，Mamba-2 取 $64\sim 128$）：

- **训练计算量**：$\mathcal{O}(L \cdot D_{\mathrm{in}} \cdot N)$，严格线性于序列长度 $L$；
- **自回归单步推理显存**：每层仅需保存形状为 $(B, D_{\mathrm{in}}, N)$ 的固定隐状态张量（与已生成的上下文长度 $L$ **完全无关**！）。

## 关键数学机制推导

### 1. 连续状态方程的零阶保持（ZOH）精确离散化

连续时间一维输入-输出状态空间系统（各通道独立）写作线性常微分方程组：

$$
\frac{\mathrm{d}\mathbf{h}(t)}{\mathrm{d}t} = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t), \qquad y(t) = \mathbf{C}\mathbf{h}(t)
$$

其中 $\mathbf{h}(t) \in \mathbb{R}^N$，$\mathbf{A} \in \mathbb{R}^{N \times N}$，$\mathbf{B} \in \mathbb{R}^{N \times 1}$，$\mathbf{C} \in \mathbb{R}^{1 \times N}$。

??? note "推导：零阶保持（ZOH）离散化公式与 LTI 卷积核等价性"
    **1. 积分因子求解 ZOH 离散化**：
    假设离散步长为 $\Delta > 0$，在区间 $[k\Delta, (k+1)\Delta]$ 上输入保持常值 $x(t) \equiv x_k$。两边左乘积分因子 $e^{-\mathbf{A}t}$：

    $$
    \frac{\mathrm{d}}{\mathrm{d}t}\!\left(e^{-\mathbf{A}t}\mathbf{h}(t)\right) = e^{-\mathbf{A}t}\mathbf{B}x_k
    $$

    从 $k\Delta$ 积分至 $(k+1)\Delta$ 并整理，记 $\mathbf{h}_k = \mathbf{h}(k\Delta)$：

    $$
    \mathbf{h}_{k+1} = e^{\Delta \mathbf{A}}\mathbf{h}_k + \left(\int_{0}^{\Delta} e^{\mathbf{A}\tau}\,\mathrm{d}\tau\right)\mathbf{B}x_k
    $$

    当 $\mathbf{A}$ 可逆时，矩阵积分 $\int_0^\Delta e^{\mathbf{A}\tau}\,\mathrm{d}\tau = \mathbf{A}^{-1}(e^{\Delta \mathbf{A}} - \mathbf{I})$，由此得到精确离散转移矩阵：

    $$
    \overline{\mathbf{A}} = \exp(\Delta \mathbf{A}), \qquad \overline{\mathbf{B}} = (\Delta \mathbf{A})^{-1}(\exp(\Delta \mathbf{A}) - \mathbf{I}) \cdot \Delta \mathbf{B}
    $$

    在 Mamba 中 $\mathbf{A}$ 采用**负对角矩阵**（保证系统稳定不发散），且一阶近似 $\overline{\mathbf{B}} \approx \Delta \mathbf{B}$ 即可高精度逐元素计算，无需矩阵求逆！

    **2. LTI 卷积视角（S4）与 HiPPO 记忆机制**：
    当 $(\overline{\mathbf{A}}, \overline{\mathbf{B}}, \mathbf{C})$ 不随时间变化且 $\mathbf{h}_{-1} = \mathbf{0}$ 时，展开递推得：

    $$
    y_k = \sum_{j=0}^{k} \mathbf{C}\overline{\mathbf{A}}^{k-j}\overline{\mathbf{B}} x_j = (\overline{\mathbf{K}} * \mathbf{x})_k, \qquad \overline{\mathbf{K}} = \left(\mathbf{C}\overline{\mathbf{B}},\; \mathbf{C}\overline{\mathbf{A}}\overline{\mathbf{B}},\; \dots,\; \mathbf{C}\overline{\mathbf{A}}^{L-1}\overline{\mathbf{B}}\right)
    $$

    配合 **HiPPO（High-Order Polynomial Projection Operators）**理论构造的特殊 $\mathbf{A}$ 矩阵（将历史信号在线最优投影至勒让德正交多项式基上），隐状态 $\mathbf{h}_t$ 得以在固定维度内无遗忘地压缩长程历史轨迹。

### 2. Mamba 选择性机制与并行结合律前缀扫描（Parallel Associative Scan）

将离散参数变为输入 $x_t$ 的函数：$\Delta_t = \operatorname{softplus}(\mathbf{W}_\Delta x_t + b_\Delta)$、$\mathbf{B}_t = \mathbf{W}_B x_t$、$\mathbf{C}_t = \mathbf{W}_C x_t$。

- **与经典门控 RNN 的本质联系**：观察单维对角形式 $h_t = e^{\Delta_t A} h_{t-1} + \Delta_t B_t x_t$（其中 $A < 0$）：
  - 当当前输入是关键信息时，模型输出大 $\Delta_t \implies \overline{A}_t = e^{\Delta_t A} \to 0$，**清空旧状态并全力写入当前输入 $x_t$**；
  - 当当前输入是无关填充/噪声时，模型输出小 $\Delta_t \to 0 \implies \overline{A}_t \to 1, \overline{B}_t \to 0$，**忽略当前输入并完美保留历史记忆 $h_{t-1}$**！
  因此 $\Delta_t$ 严格等价于连续时间下的广义自适应遗忘/输入门。

??? note "推导：为何时变线性递推仍可 $\mathcal{O}(\log L)$ 并行？"
    虽然时变参数 $(\overline{\mathbf{A}}_t, \overline{\mathbf{B}}_t x_t)$ 打破了全局卷积（不能再用 FFT），但一阶线性递推 $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{u}_t$（其中 $\mathbf{a}_t = \overline{\mathbf{A}}_t$，$\mathbf{u}_t = \overline{\mathbf{B}}_t x_t$）对应的仿射变换复合满足**严格结合律**！

    定义二元算子 $\otimes$ 作用于元素对 $(\mathbf{a}, \mathbf{u})$：

    $$
    (\mathbf{a}_2, \mathbf{u}_2) \otimes (\mathbf{a}_1, \mathbf{u}_1) = \left( \mathbf{a}_2 \odot \mathbf{a}_1,\;\; \mathbf{a}_2 \odot \mathbf{u}_1 + \mathbf{u}_2 \right)
    $$

    验证结合律：对任意三元组，展开两步复合均有：

    $$
    \big((\mathbf{a}_3, \mathbf{u}_3) \otimes (\mathbf{a}_2, \mathbf{u}_2)\big) \otimes (\mathbf{a}_1, \mathbf{u}_1)
    = \left(\mathbf{a}_3\mathbf{a}_2\mathbf{a}_1,\;\; \mathbf{a}_3\mathbf{a}_2\mathbf{u}_1 + \mathbf{a}_3\mathbf{u}_2 + \mathbf{u}_3\right)
    = (\mathbf{a}_3, \mathbf{u}_3) \otimes \big((\mathbf{a}_2, \mathbf{u}_2) \otimes (\mathbf{a}_1, \mathbf{u}_1)\big)
    $$

    因此，利用经典的 **Blelloch / Hillis-Steele 并行前缀扫描算法**，可在仅 $\lceil \log_2 L \rceil$ 轮并行步内一次性算出全部时刻的隐状态 $\mathbf{h}_1, \dots, \mathbf{h}_L$！Mamba 在 CUDA 核中进一步将离散化与并行扫描融合进 GPU SRAM（类似 FlashAttention 的 IO 感知设计），消除 HBM 中间状态读写。

## 底层算子级 PyTorch 实现（并行结合律扫描 vs 串行递推数值等价验证）

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


def parallel_associative_scan(a: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """
    Hillis-Steele 倍增法并行前缀扫描，求解 h_t = a_t * h_{t-1} + u_t
    输入 a, u 形状均为 (B, L, D, N)，时间并行深度 O(log L)
    """
    a_cur = a.clone()
    u_cur = u.clone()
    L = a.size(1)
    step = 1
    while step < L:
        a_prev = a_cur[:, :-step]
        u_prev = u_cur[:, :-step]
        # 并行复合: (a_t, u_t) <- (a_t * a_{t-step}, a_t * u_{t-step} + u_t)
        u_new = a_cur[:, step:] * u_prev + u_cur[:, step:]
        a_new = a_cur[:, step:] * a_prev
        a_cur = torch.cat([a_cur[:, :step], a_new], dim=1)
        u_cur = torch.cat([u_cur[:, :step], u_new], dim=1)
        step *= 2
    return u_cur


def sequential_scan(a: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """串行参考递推实现，用于验证并行扫描与 O(1) 推理态完全一致"""
    B, L, D, N = a.shape
    h = torch.zeros((B, D, N), device=a.device, dtype=a.dtype)
    hs = []
    for t in range(L):
        h = a[:, t] * h + u[:, t]
        hs.append(h)
    return torch.stack(hs, dim=1)


class SelectiveSSM(nn.Module):
    """Mamba (S6) 核心选择性状态空间算子"""

    def __init__(self, d_inner: int = 64, d_state: int = 16) -> None:
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        # 对角 A 初始化为负值（S4D-Real 初始化）确保状态衰减稳定
        A_init = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A_init))
        self.D_skip = nn.Parameter(torch.ones(d_inner))

        # 输入依赖投影：一次性生成 Delta_t, B_t, C_t
        self.dt_proj = nn.Linear(d_inner, d_inner)
        self.B_proj = nn.Linear(d_inner, d_state, bias=False)
        self.C_proj = nn.Linear(d_inner, d_state, bias=False)

    def forward(self, x: torch.Tensor, use_parallel: bool = True) -> torch.Tensor:
        # x: (B, L, D)
        A = -torch.exp(self.A_log)                             # (D, N) < 0
        delta = F.softplus(self.dt_proj(x))                    # (B, L, D) > 0
        B_t = self.B_proj(x)                                   # (B, L, N)
        C_t = self.C_proj(x)                                   # (B, L, N)

        # 对角 ZOH 离散化: A_bar = exp(delta * A), u_t = delta * B_t * x_t
        delta_A = torch.einsum("bld,dn->bldn", delta, A)
        A_bar = torch.exp(delta_A)
        u = torch.einsum("bld,bln->bldn", delta * x, B_t)

        h = parallel_associative_scan(A_bar, u) if use_parallel else sequential_scan(A_bar, u)
        y = torch.einsum("bldn,bln->bld", h, C_t) + x * self.D_skip
        return y


if __name__ == "__main__":
    ssm = SelectiveSSM(d_inner=32, d_state=16)
    x = torch.randn(2, 48, 32)
    y_par = ssm(x, use_parallel=True)
    y_seq = ssm(x, use_parallel=False)
    print(f"Output shape: {tuple(y_par.shape)} | Parallel vs Sequential max diff: {(y_par - y_seq).abs().max().item():.2e}")
```

## 序列建模架构全景对比

| 架构 | 训练时间复杂度 | 单步推理状态显存 | 精确上下文拷贝（大海捞针） | 代表演进 |
| :--- | :---: | :---: | :---: | :--- |
| **标准 Transformer** | $\mathcal{O}(L^2 d)$ | $\mathcal{O}(L d)$（线性增长） | **极强（显式保存 KV）** | LLaMA / Qwen / DeepSeek |
| **Linear Attention** | $\mathcal{O}(L d^2)$ | $\mathcal{O}(d^2)$（恒定） | 弱（缺少选择性遗忘） | RWKV-4 / RetNet / GLA |
| **LTI SSM（S4）** | $\mathcal{O}(L \log L \cdot d)$ | $\mathcal{O}(d N)$（恒定） | 弱（时不变滤波器） | S4 / H3 / Hyena |
| **Mamba (S6) / Mamba-2** | $\mathcal{O}(L d N)$ | $\mathcal{O}(d N)$（恒定） | 中~强（受限状态容量 $N$） | Mamba-2（SSD 状态空间对偶） |
| **混合架构（Hybrid）** | 近似线性 | 极低（仅少数层有 KV） | **极强** | **Jamba / Zamba / Qwen3-Next** |

## 工业训练与推理失效模式

!!! warning "典型失效模式与架构对策"
    1. **固定状态维度的信息论检索瓶颈（Recall Wall）**：无论选择机制多精妙，单层隐状态维度 $D \times N$ 是固定常数；当任务要求从 100k 上下文中一字不差地提取任意电话号码或做多步字典查表（Verbatim Copying / Associative Recall）时，纯 SSM 会受香农容量上限约束而落后于保留完整 KV 的 Transformer。当前最成功的工业解法是 **Hybrid 架构**（例如每 6~8 层 Mamba 插入 1 层 GQA 注意力，兼得 $6\times$ KV 压缩与满血检索精度）。
    2. **离散化步长 $\Delta$ 与 $\mathbf{A}$ 的数值初始化敏感**：若 $\mathbf{A}$ 出现正实部特征值，指数 $\exp(\Delta A)$ 会瞬间爆炸为 `inf`；因此工业实现严格在 log 域参数化 $\mathbf{A} = -\exp(\mathbf{A}_{\log})$，并在 FP32 下执行前缀扫描防止长序列累积误差。
    3. **Mamba-2 的硬件演进（SSD 对偶）**：Mamba-1 的逐元素扫描无法直接利用 GPU Tensor Core 的矩阵乘法算力；**Mamba-2** 证明了标量对角 $\mathbf{A}_t = a_t \mathbf{I}$ 的状态空间模型严格对偶于带半可分掩码的**分块结构化注意力（Structured State Space Duality, SSD）**，从而全面跑满 Tensor Core `matmul` 算力。

- **扩展阅读**：Albert Gu et al., *Efficiently Modeling Long Sequences with Structured State Spaces (S4)* (ICLR 2022)；Albert Gu & Tri Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* (2023) & *Transformers are SSMs (Mamba-2)* (ICML 2024)。

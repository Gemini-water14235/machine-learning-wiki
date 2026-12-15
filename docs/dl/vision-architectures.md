# 现代视觉骨干架构演进（ResNetv2 → ConvNeXt → ViT → Swin）

> 本文承接 [卷积神经网络（CNN）基础](cnn.md) 与 [注意力机制与 Transformer 基础](transformer.md)，从**梯度流动力学、计算复杂度缩放与归纳偏置权衡**三个维度，深度拆解现代视觉骨干网络如何跨越百层瓶颈并融合卷积与自注意力两大范式。

## 演进动机与瓶颈量化

视觉骨干的十年演进本质上是对三道瓶颈的连续突破：

1. **Post-Activation 残差截断（ResNetv1 → ResNetv2）**：原始 ResNet 写作 $\mathbf{x}_{l+1} = \operatorname{ReLU}(\mathbf{x}_l + \mathcal{F}(\mathbf{x}_l))$，恒等主干上的 `ReLU` 截断了负值信号，使跨层传播偏离纯恒等映射，在千层网络下梯度再次退化。
2. **ViT 的二次复杂度墙与多尺度缺失**：将图像按 $P \times P$ 切块（Patchify）送入全局自注意力时，token 数为 $N = \frac{H}{P}\frac{W}{P}$，自注意力复杂度为 $\mathcal{O}(N^2 C)$。当高分辨率密集预测任务（目标检测/语义分割）输入 $H=W=1024$、采用细粒度 $P=4$ 时，$N = 65{,}536$，单头注意力矩阵高达 $N^2 \approx 4.3 \times 10^9$ 个元素（FP16 下仅单层单头即占 **8.6 GB** 显存！），完全不可行。
3. **卷积 vs 注意力归纳偏置之争**：纯 ViT 缺乏平移等变性与局部性归纳偏置，在中小数据集上从头训练显著弱于 CNN；反之传统小核 CNN（$3 \times 3$）的有效感受野增长缓慢。**ConvNeXt** 与 **Swin Transformer** 分别从“现代化大核纯卷积”和“分层局部移位窗口注意力”两条路线走向架构收敛。

## 架构数据流与 FLOPs 精确核算

```mermaid
flowchart LR
    subgraph ResV2["Pre-Act ResNetv2 Bottleneck"]
        R0["X (B, C, H, W)"] --> R1["BN -> ReLU -> 1x1 (C/4)"]
        R1 --> R2["BN -> ReLU -> 3x3 (C/4)"]
        R2 --> R3["BN -> ReLU -> 1x1 (C)"]
        R0 --> RAdd(("+ 恒等主干"))
        R3 --> RAdd
    end

    subgraph CNX["ConvNeXt Inverted Bottleneck"]
        C0["X (B, C, H, W)"] --> C1["DWConv 7x7 (C)"]
        C1 --> C2["LayerNorm -> 1x1 (4C) -> GELU"]
        C2 --> C3["1x1 (C) -> LayerScale gamma"]
        C0 --> CAdd(("+ 残差"))
        C3 --> CAdd
    end

    subgraph Swin["Swin Transformer 连续双块"]
        S0["X (B, H, W, C)"] --> S1["LN -> W-MSA (窗口 MxM)"]
        S0 --> SA1(("+"))
        S1 --> SA1
        SA1 --> S2["LN -> MLP (4C)"]
        SA1 --> SA2(("+"))
        S2 --> SA2
        SA2 --> S3["Cyclic Shift -> LN -> SW-MSA<br/>(带掩码跨窗口交互)"]
        SA2 --> SA3(("+"))
        S3 --> SA3
        SA3 --> S4["Patch Merging<br/>(B, H/2, W/2, 2C)"]
    end
```

### 全局 MSA 与窗口注意力（W-MSA）FLOPs 严格对比

设特征图空间尺寸为 $h \times w$、通道数为 $C$，窗口边长为 $M$（常取 $M = 7$，共 $\frac{hw}{M^2}$ 个非重叠窗口）。忽略 softmax 与偏置的次要开销，每个线性投影（Q/K/V/O 共 $4$ 个 $C \times C$ 矩阵）对每个像素耗费 $4C^2$ 乘加，注意力矩阵乘法对长度为 $N$ 的序列耗费 $2 N^2 C$：

$$
\Omega(\mathrm{MSA}) = 4hwC^2 + 2(hw)^2 C
$$

$$
\Omega(\mathrm{W\text{-}MSA}) = 4hwC^2 + \frac{hw}{M^2} \cdot 2(M^2)^2 C = 4hwC^2 + 2M^2 hwC
$$

当窗口大小 $M$ 固定（如 $M=7$）时，W-MSA 的计算量关于图像像素数 $hw$ **严格线性**，彻底消除了高分辨率密集任务中的二次方爆炸！

## 关键数学机制推导

### 1. Pre-Activation ResNetv2 的纯恒等梯度流

将 BN 与 ReLU 前移至残差分支内部后，状态转移变为纯粹加法：

$$
\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\operatorname{ReLU}(\operatorname{BN}(\mathbf{x}_l)); \mathcal{W}_l) \implies \mathbf{x}_L = \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\hat{\mathbf{x}}_i; \mathcal{W}_i)
$$

前向特征与反向梯度 $\frac{\partial \mathcal{L}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{L}}{\partial \mathbf{x}_L}\left(\mathbf{I} + \frac{\partial}{\partial \mathbf{x}_l}\sum \mathcal{F}\right)$ 均不再经过任何非线性激活截断，使得超过 1000 层的残差网络也能稳定收敛。

### 2. ConvNeXt 的五大现代化改造与 LayerScale

ConvNeXt 以标准 ResNet-50 为起点，用纯卷积复刻了分层视觉 Transformer 的宏微观设计：

- **宏观比例与 Patchify Stem**：阶段堆叠比由 `(3, 4, 6, 3)` 改为 `(3, 3, 9, 3)`；首层 $7\times 7$ 步长 2 卷积 + 池化替换为无重叠 $4 \times 4, \text{stride}=4$ 卷积（等价 ViT Patchify）。
- **倒残差大核深度卷积（Inverted Bottleneck）**：将 `DWConv 7x7` 前置于窄通道 $C$（计算量仅占总 FLOPs 的约 2%），随后用两个 $1 \times 1$ 卷积扩宽至 $4C$ 再压回 $C$，在低成本下把单层感受野扩展至 $7 \times 7$。
- **LayerScale 稳定性机制**：在残差分支末端乘以初始化为极小值（如 $10^{-6}$）的可学习逐通道向量 $\boldsymbol{\gamma} \in \mathbb{R}^C$：$\mathbf{x}_{l+1} = \mathbf{x}_l + \boldsymbol{\gamma} \odot \mathcal{F}(\mathbf{x}_l)$，保证极深网络在训练初期近似恒等映射，消除梯度爆炸。

### 3. Swin Transformer：循环移位（Cyclic Shift）与 2D 相对位置偏置

若仅在固定 $M \times M$ 窗口内做注意力，不同窗口间永远无法交换信息。Swin 在偶数层使用常规划分（W-MSA），在奇数层将窗口向右下平移 $(\lfloor M/2 \rfloor, \lfloor M/2 \rfloor)$（SW-MSA）。

??? note "推导：Cyclic Shift 等价批量计算与 2D 相对位置偏置表映射"
    **1. 为什么用 Cyclic Shift + Attention Mask 而非直接零填充？**
    直接平移 $2 \times 2$ 窗口网格会产生 $3 \times 3 = 9$ 个碎片窗口（部分小于 $M \times M$），填充后计算量暴增 $2.25\times$。Swin 对特征图沿高度和宽度向左上循环滚动 `torch.roll(x, shifts=(-M//2, -M//2), dims=(1, 2))`，窗口总数严格保持为原来的 $\frac{hw}{M^2}$ 个！
    代价是边缘窗口内拼入了原本位于图像对侧、空间上不相邻的区域。为此只需预先构造一个静态区域编号图（给原图 9 个分块赋予唯一 ID），对同一移位窗口内属于不同区域 ID 的像素对 $(p, q)$ 在注意力 logits 上施加 $-\infty$（实际实现加 `-100.0`），最后计算完再反向 `torch.roll` 恢复空间位置——**零额外窗口开销实现精确跨窗口注意力**！

    **2. 2D 相对位置偏置（Relative Position Bias）**：
    相比绝对位置编码，Swin 在注意力打分中直接注入可学习的 2D 相对坐标偏置矩阵 $\mathbf{B} \in \mathbb{R}^{M^2 \times M^2}$：

    $$
    \operatorname{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{softmax}\!\left( \frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{B} + \mathbf{M}_{\mathrm{shift}} \right) \mathbf{V}
    $$

    在 $M \times M$ 窗口内，任意两点坐标差 $(\Delta y, \Delta x) \in [-(M-1), M-1]^2$ 仅有 $(2M-1)^2$ 种不同取值，因此只需维护极小的参数表 $\hat{\mathbf{B}} \in \mathbb{R}^{(2M-1)^2 \times H}$，通过 1D 扁平索引：

    $$
    \operatorname{idx}(p, q) = (\Delta y + M - 1) \cdot (2M - 1) + (\Delta x + M - 1)
    $$

    即可无损索引出完整偏置矩阵 $\mathbf{B}$，天然赋予 Swin 平移不变性。

## 底层算子级 PyTorch 实现（ConvNeXtBlock + Swin Shifted Window Attention）

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNeXtBlock(nn.Module):
    """ConvNeXt 核心模块：7x7 深度卷积 + Channel-Last LN + 倒残差 MLP + LayerScale"""

    def __init__(self, dim: int, layer_scale_init: float = 1e-6) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)                     # (B, C, H, W)
        x = x.permute(0, 2, 3, 1)              # (B, H, W, C)
        x = self.pwconv2(F.gelu(self.pwconv1(self.norm(x))))
        x = (self.gamma * x).permute(0, 3, 1, 2)
        return residual + x


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """(B, H, W, C) -> (B * num_windows, window_size * window_size, C)"""
    B, H, W, C = x.shape
    M = window_size
    x = x.view(B, H // M, M, W // M, M, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, M * M, C)


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """(B * num_windows, M*M, C) -> (B, H, W, C)"""
    M = window_size
    B = int(windows.shape[0] / (H * W / M / M))
    x = windows.view(B, H // M, W // M, M, M, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class ShiftedWindowAttention(nn.Module):
    """Swin Transformer 核心算子：Cyclic Shift + 2D 相对位置偏置 + 掩码局部注意力"""

    def __init__(self, dim: int, window_size: int = 7, num_heads: int = 4, shift_size: int = 0) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.M = window_size
        self.num_heads = num_heads
        self.d_head = dim // num_heads
        self.shift_size = shift_size

        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

        # (2M-1)^2 x num_heads 相对位置偏置表
        self.rel_pos_bias_table = nn.Parameter(torch.zeros((2 * self.M - 1) ** 2, num_heads))
        coords = torch.stack(
            torch.meshgrid(torch.arange(self.M), torch.arange(self.M), indexing="ij")
        ).flatten(1)  # (2, M^2)
        rel_coords = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0).contiguous()
        rel_coords[:, :, 0] += self.M - 1
        rel_coords[:, :, 1] += self.M - 1
        rel_coords[:, :, 0] *= 2 * self.M - 1
        self.register_buffer("rel_pos_index", rel_coords.sum(-1))  # (M^2, M^2)

    def _build_shift_mask(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        img_mask = torch.zeros((1, H, W, 1), device=device)
        s = self.shift_size
        h_slices = (slice(0, -self.M), slice(-self.M, -s), slice(-s, None))
        w_slices = (slice(0, -self.M), slice(-self.M, -s), slice(-s, None))
        region_id = 0
        for hs in h_slices:
            for ws in w_slices:
                img_mask[:, hs, ws, :] = region_id
                region_id += 1
        mask_win = window_partition(img_mask, self.M).squeeze(-1)  # (nW, M^2)
        attn_mask = mask_win.unsqueeze(1) - mask_win.unsqueeze(2)  # (nW, M^2, M^2)
        return attn_mask.masked_fill(attn_mask != 0, float("-inf")).masked_fill(attn_mask == 0, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = self._build_shift_mask(H, W, x.device)
        else:
            attn_mask = None

        x_win = window_partition(x, self.M)  # (B*nW, M^2, C)
        BW, N, _ = x_win.shape
        qkv = self.qkv(x_win).view(BW, N, 3, self.num_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        scores = (q @ k.transpose(-2, -1)) * (self.d_head ** -0.5)
        rel_bias = self.rel_pos_bias_table[self.rel_pos_index.view(-1)].view(N, N, self.num_heads)
        scores = scores + rel_bias.permute(2, 0, 1).unsqueeze(0)

        if attn_mask is not None:
            nW = attn_mask.shape[0]
            scores = scores.view(B, nW, self.num_heads, N, N) + attn_mask.unsqueeze(1).unsqueeze(0)
            scores = scores.view(BW, self.num_heads, N, N)

        out = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).contiguous().view(BW, N, C)
        out = window_reverse(self.proj(out), self.M, H, W)
        if self.shift_size > 0:
            out = torch.roll(out, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        return out


if __name__ == "__main__":
    cnx = ConvNeXtBlock(96)
    swin = ShiftedWindowAttention(dim=96, window_size=7, num_heads=4, shift_size=3)
    x_img = torch.randn(2, 96, 28, 28)
    print("ConvNeXt out:", tuple(cnx(x_img).shape))
    print("Swin SW-MSA out:", tuple(swin(x_img.permute(0, 2, 3, 1)).shape))
```

## 主流现代视觉骨干横向对比

| 架构 | 核心算子 | 空间复杂度（关于像素数 $hw$） | 多尺度金字塔 | 视觉归纳偏置强度 | 典型最佳场景 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **ResNetv2** | Pre-Act $3\times 3$ 瓶颈卷积 | $\mathcal{O}(hw)$ | 是（4 阶段） | 强 | 工业实时视觉基线、小数据微调 |
| **ConvNeXt** | $7\times 7$ 深度卷积 + 倒残差 + LN | $\mathcal{O}(hw)$ | 是（4 阶段） | 强 | 端侧/高吞吐检测分割、纯卷积高精度方案 |
| **ViT** | 全局 Multi-Head Self-Attention | $\mathcal{O}((hw)^2 / P^4)$ | 否（各向同性） | 弱 | 超大规模预训练（CLIP / DINOv2 / VLM 视觉编码器） |
| **Swin Transformer** | 窗口注意力 W-MSA + 移位 SW-MSA | $\mathcal{O}(M^2 hw)$ | 是（Patch Merging） | 中 | 高分辨率密集预测（检测/分割/医学影像） |

## 工业训练失效模式与调优对策

!!! warning "典型失效模式与调优经验"
    1. **纯 ViT 在小数据集（如 ImageNet-1K 无强增强）上严重过拟合**：缺少局部平移归纳偏置使 ViT 容易死记低频背景；工业实践必须配合 **RandAugment + Mixup + CutMix + Stochastic Depth (DropPath)** 与 **AdamW + Cosine Decay**（DeiT 训练配方），或直接使用大规模自监督预训练权重（如 DINOv2 / SigLIP）。
    2. **ViT 注意力图出现“高范数背景伪影 Token”**：大规模训练的 ViT 会把低信息背景 patch 挪作全局信息暂存区（产生异常高 L2 范数），破坏特征图语义对齐；现代改进是在输入序列拼接若干可学习的 **Register Tokens** 专职承担全局缓存。
    3. **Swin 输入任意分辨率时的边界 Padding**：W-MSA 要求特征图边长能被窗口大小 $M$ 整除；在检测/分割任务处理非规整长宽比图像时，必须在进入每阶段前动态右/下零填充并在输出时精确裁剪还原。

- **扩展阅读**：Kaiming He et al., *Identity Mappings in Deep Residual Networks* (ECCV 2016)；Alexey Dosovitskiy et al., *An Image is Worth 16x16 Words (ViT)* (ICLR 2021)；Ze Liu et al., *Swin Transformer* (ICCV 2021)；Zhuang Liu et al., *ConvNeXt* (CVPR 2022)。

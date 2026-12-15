# 卷积神经网络（CNN）

## 概念与直观理解

如果用全连接层（MLP）直接处理一张 $224 \times 224 \times 3$ 的图像，仅第一层含 $1000$ 个神经元就需要 $1.5 \times 10^8$ 个参数，且彻底丢弃了像素的二维空间邻域结构。

**卷积神经网络（Convolutional Neural Network, CNN）**将视觉领域的两个强归纳偏置直接写进了网络结构中：

- **局部连接（Local Connectivity）**：每个神经元只关注输入图像的一小块局部窗口（如 $3 \times 3$），因为边缘、纹理等底层视觉模式具有强局部相关性；
- **权值共享（Weight Sharing）**：同一个卷积核滑过整张特征图，不仅将参数量压缩数个数量级，还赋予网络天然的**平移等变性（Translation Equivariance）**——物体平移到图像另一侧，对应的激活特征图也会同步平移。

## 数学原理与推导

### 1. 二维离散卷积（互相关）与输出尺寸公式

深度学习框架中常称的 2D 卷积严格来说是**互相关（Cross-Correlation）**运算（不翻转卷积核，因权重可学习故完全等价）。给定输入特征图 $\mathbf{X} \in \mathbb{R}^{C_{\mathrm{in}} \times H \times W}$ 与输出通道数为 $C_{\mathrm{out}}$ 的卷积核 $\mathbf{W} \in \mathbb{R}^{C_{\mathrm{out}} \times C_{\mathrm{in}} \times K_h \times K_w}$：

$$
\mathbf{Y}_{o, i, j} = b_o + \sum_{c=0}^{C_{\mathrm{in}}-1} \sum_{u=0}^{K_h-1} \sum_{v=0}^{K_w-1} \mathbf{W}_{o, c, u, v} \, \mathbf{X}_{c,\; i \cdot S + u \cdot D,\; j \cdot S + v \cdot D}
$$

设输入边长为 $H$，卷积核大小为 $K$，零填充（Padding）为 $P$，步长（Stride）为 $S$，空洞率（Dilation）为 $D$（常规卷积 $D=1$），则输出特征图尺寸为：

$$
H_{\mathrm{out}} = \left\lfloor \frac{H + 2P - D(K - 1) - 1}{S} \right\rfloor + 1
$$

- 参数量（含偏置）：$C_{\mathrm{out}} \times (C_{\mathrm{in}} \times K_h \times K_w + 1)$（**与输入图像分辨率 $H, W$ 无关**！）。

### 2. 感受野（Receptive Field）递推公式

特征图上单个像素能“看到”的原始输入图像区域大小称为**感受野**。记第 $l$ 层卷积核尺寸为 $k_l$、步长为 $s_l$，累计总步长为 $j_l = \prod_{i=1}^{l} s_i$（初始 $r_0 = 1, j_0 = 1$），则递推公式为：

$$
r_l = r_{l-1} + (k_l - 1) \cdot j_{l-1}
$$

!!! tip "VGG 的关键洞察：堆叠小卷积核胜过单个大卷积核"
    两层 $3 \times 3$ 卷积（步长 1）堆叠后的感受野为 $1 + 2 + 2 = 5$，与一层 $5 \times 5$ 卷积相同；但参数量从 $25 C^2$ 降至 $18 C^2$（节省 28%），且多了一次非线性激活函数，表达力更强。同理，三层 $3 \times 3$ 等价于 $7 \times 7$ 感受野而参数减少近半。

### 3. 深度退化问题与残差连接（ResNet）

当 CNN 堆叠超过 20 层后，即便配合 BatchNorm 消除了梯度消失，训练误差仍会反常上升——这就是**网络退化问题（Degradation Problem）**，根源在于多层非线性块很难精确逼近恒等映射 $H(\mathbf{x}) = \mathbf{x}$。

**ResNet** 引入跨层恒等捷径（Skip Connection），让网络块转而学习残差函数 $F(\mathbf{x}) = H(\mathbf{x}) - \mathbf{x}$：

$$
\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l, \mathcal{W}_l)
$$

展开至任意深层 $L$ 并求反向梯度：

$$
\mathbf{x}_L = \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i) \implies \frac{\partial \mathcal{L}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{L}}{\partial \mathbf{x}_L} \left( \mathbf{I} + \frac{\partial}{\partial \mathbf{x}_l} \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i) \right)
$$

括号中的恒等项 $\mathbf{I}$ 为梯度打造了一条从深层直通浅层的**“高速公路”**，彻底解决了百层乃至千层深度网络的训练难题，并成为后续 Transformer 架构的核心组件。

### 4. 轻量化变体：深度可分离卷积与 $1 \times 1$ 卷积

- **$1 \times 1$ 卷积**：不改变空间分辨率，本质上是对每个像素位置做跨通道全连接，用于低成本升降通道维度（如 ResNet Bottleneck）；
- **深度可分离卷积（Depthwise Separable Conv，MobileNet 核心）**：将标准卷积拆分为“逐通道空间卷积（Depthwise）+ $1 \times 1$ 逐点融合（Pointwise）”，计算量约为标准卷积的 $\frac{1}{C_{\mathrm{out}}} + \frac{1}{K^2}$（$3 \times 3$ 时缩减至约 $1/9$）。

## 代码示例（PyTorch 残差块与轻量 ResNet 主干）

```python
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """标准 ResNet BasicBlock（含下采样投影捷径）"""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv_path = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv_path(x) + self.shortcut(x))


if __name__ == "__main__":
    block = ResidualBlock(in_ch=64, out_ch=128, stride=2)
    x = torch.randn(4, 64, 56, 56)
    y = block(x)
    print("Output shape:", tuple(y.shape))  # (4, 128, 28, 28)
```

## 经典 CNN 架构演进一览

| 架构 | 年份 | 核心创新 | 历史意义 |
| :--- | :---: | :--- | :--- |
| **LeNet-5** | 1998 | Conv + Pooling + FC 范式 | 确立现代 CNN 基本结构 |
| **AlexNet** | 2012 | ReLU、Dropout、GPU 并行训练 | 引爆深度学习视觉革命 |
| **VGGNet** | 2014 | 全部使用 $3 \times 3$ 小卷积核堆叠 | 证明深度提升的巨大收益 |
| **ResNet** | 2015 | 残差捷径 + Bottleneck | 突破百层深度极限，梯度高速公路 |
| **MobileNet / ConvNeXt** | 2017–2022 | 深度可分离卷积、大核（$7\times 7$）+ LayerNorm + GELU | 移动端高效推理与现代纯卷积复兴 |

## 常见坑点与扩展阅读

!!! warning "常见坑点"
    1. **`Conv2d` 后接 `BatchNorm2d` 时忘记设 `bias=False`**：BatchNorm 的减均值操作会完全抵消卷积层偏置，保留 `bias=True` 既浪费参数又略微拖慢计算。
    2. **混淆平移等变性与平移不变性**：标准卷积本身是**平移等变**的（输入移、特征图跟着移），真正带来近似**平移不变性**的是后续的池化（尤其是全局平均池化 GAP）。
    3. **感受野盲区**：理论感受野虽然覆盖全图，但有效感受野（Effective Receptive Field）呈高斯分布集中在中心小区域，需要全局长程建模时常引入自注意力或大核卷积。

- **扩展阅读**：Kaiming He et al., *Deep Residual Learning for Image Recognition* (CVPR 2016)；Zhuang Liu et al., *A ConvNet for the 2020s (ConvNeXt)* (CVPR 2022)。

!!! tip "进阶架构子词条"
    - 深入 Pre-Activation ResNetv2、ConvNeXt 大核倒残差与 LayerScale、ViT 与 Swin Transformer 移位窗口 FLOPs 推导与算子实现：[现代视觉骨干架构演进（ResNetv2 → ConvNeXt → ViT → Swin）](vision-architectures.md)
    - 从规则 2D 网格扩展至非欧不规则图拓扑：[图神经网络架构（GCN / GAT / GraphSAGE / MPNN）](gnn-architectures.md)

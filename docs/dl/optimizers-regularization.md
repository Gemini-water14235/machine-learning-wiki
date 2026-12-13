# 优化器与正则化

## 概念与直观理解

深度神经网络的损失曲面是极高维的非凸地形，布满狭长峡谷、平坦高原与大量鞍点。仅仅依靠朴素的小批量随机梯度下降（SGD）往往收敛缓慢且对学习率极度敏感。

现代深度学习训练体系由三大支柱共同保证“训得快、训得稳、泛化好”：

1. **自适应优化器与学习率调度**：动量加速穿过峡谷，自适应步长平衡不同参数梯度量级，配合 Warmup 与 Cosine 退火精细收敛；
2. **归一化层（Normalization）**：动态稳定隐藏层激活分布，平滑损失地形；
3. **正则化技术**：解耦权重衰减（AdamW）、Dropout、数据增强与早停，防止高容量网络死记硬背训练样本。

## 数学原理与推导

### 1. 从 SGD 到 AdamW

记第 $t$ 步随机梯度为 $\mathbf{g}_t = \nabla_{\boldsymbol{\theta}} \mathcal{L}_t(\boldsymbol{\theta}_{t-1})$，学习率为 $\eta_t$：

- **SGD + Momentum**：引入指数滑动平均速度 $\mathbf{m}_t$，在一致方向加速、在震荡方向相互抵消：

$$
\mathbf{m}_t = \beta \mathbf{m}_{t-1} + \mathbf{g}_t, \qquad \boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \eta_t \mathbf{m}_t
$$

- **RMSProp**：维护梯度平方的滑动平均 $\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$，为梯度大的参数缩小步长、梯度小的参数放大步长：$\boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \frac{\eta_t}{\sqrt{\mathbf{v}_t} + \epsilon} \mathbf{g}_t$。
- **Adam（Adaptive Moment Estimation）**：结合一阶动量 $\mathbf{m}_t$、二阶方差估计 $\mathbf{v}_t$ 及初始零偏置修正：

$$
\begin{aligned}
\mathbf{m}_t &= \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\mathbf{g}_t, & \hat{\mathbf{m}}_t &= \frac{\mathbf{m}_t}{1 - \beta_1^t} \\
\mathbf{v}_t &= \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)\mathbf{g}_t \odot \mathbf{g}_t, & \hat{\mathbf{v}}_t &= \frac{\mathbf{v}_t}{1 - \beta_2^t} \\
\boldsymbol{\theta}_t &= \boldsymbol{\theta}_{t-1} - \eta_t \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}
\end{aligned}
$$

!!! important "为什么现代训练几乎一律用 AdamW 而不是 Adam + $L_2$ 正则？"
    在朴素 SGD 中，给损失加上 $\frac{\lambda}{2}\|\boldsymbol{\theta}\|_2^2$ 等价于每步将权重按比例收缩 $\boldsymbol{\theta}_t \leftarrow (1 - \eta \lambda)\boldsymbol{\theta}_{t-1} - \eta \mathbf{g}_t$（权重衰减 Weight Decay）。

    但在 **Adam** 中，如果把 $L_2$ 梯度 $\lambda\boldsymbol{\theta}$ 直接混入 $\mathbf{g}_t$，它随后会被自适应分母 $\sqrt{\hat{\mathbf{v}}_t}$ 缩放——导致历史梯度大的参数权重衰减反而变弱，正则化失效！**AdamW（Decoupled Weight Decay）**将权重衰减项从梯度自适应缩放中解耦出来，直接更新：

    $$
    \boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \eta_t \left(\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} + \lambda \boldsymbol{\theta}_{t-1}\right)
    $$

### 2. 归一化层：BatchNorm vs LayerNorm vs RMSNorm

设隐藏层激活张量形状为 $(B, L, D)$（序列模型）或 $(B, C, H, W)$（视觉模型）：

| 归一化方法 | 统计均值与方差的维度 | 是否依赖 Batch Size | 推理时行为 | 主流适用架构 |
| :--- | :--- | :---: | :--- | :--- |
| **BatchNorm (BN)** | 跨批次与空间 $(B, H, W)$，按通道 $C$ 独立计算 | **强依赖**（小 Batch 会崩） | 使用训练期维护的滑动均值/方差 | CNN（ResNet 等视觉网络） |
| **LayerNorm (LN)** | 单个样本的特征维 $D$ 内计算 | 不依赖 | 与训练完全一致 | Transformer（BERT / GPT-2 / ViT） |
| **GroupNorm (GN)** | 将通道分为 $G$ 组，单样本组内计算 | 不依赖 | 与训练完全一致 | 目标检测/分割（小 Batch 视觉任务） |
| **RMSNorm** | 单样本特征维仅按均方根缩放（省去减均值） | 不依赖 | 与训练完全一致，计算更快 | 现代 LLM（LLaMA / Gemma / Qwen） |

RMSNorm 因其简洁高效已成为现代大模型标配：

$$
\operatorname{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon}} \odot \boldsymbol{\gamma}
$$

### 3. Dropout（Inverted Dropout）

训练期以丢弃概率 $p$ 独立随机将神经元输出置零，其余未丢弃神经元乘以 $\frac{1}{1-p}$ 保持期望不变（Inverted Dropout）：

$$
\tilde{\mathbf{h}} = \frac{\mathbf{m} \odot \mathbf{h}}{1 - p}, \qquad m_j \stackrel{\text{i.i.d.}}{\sim} \operatorname{Bern}(1 - p)
$$

这样**测试推理期无需做任何权重缩放**，直接使用原网络即可。Dropout 既破坏了神经元间脆弱的共适应（Co-adaptation），也可近似视为对指数级个共享权重子网络的隐式集成平均。

### 4. 学习率调度（Warmup + Cosine Annealing）

大模型与 Transformer 训练初期参数随机、二阶矩估计 $\mathbf{v}_t$ 方差大，直接上大学习率易导致梯度震荡发散。标准工业配方为**线性预热（Linear Warmup） + 余弦退火（Cosine Decay）**：

$$
\eta_t = \begin{cases}
\eta_{\max} \cdot \frac{t}{T_{\mathrm{warmup}}}, & t \le T_{\mathrm{warmup}} \\
\eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\!\left(\pi \frac{t - T_{\mathrm{warmup}}}{T_{\max} - T_{\mathrm{warmup}}}\right)\right), & t > T_{\mathrm{warmup}}
\end{cases}
$$

## 代码示例（PyTorch 标准 AdamW + Warmup Cosine + 参数分组权重衰减）

```python
import math
import torch
import torch.nn as nn


def build_optimizer_and_scheduler(
    model: nn.Module,
    max_lr: float = 3e-4,
    weight_decay: float = 0.01,
    warmup_steps: int = 500,
    total_steps: int = 10_000,
):
    """工业级最佳实践：不对 bias 和 Normalization 参数施加权重衰减"""
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "bias" in name or "norm" in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=max_lr,
        betas=(0.9, 0.95),
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler
```

## 常见坑点与扩展阅读

!!! warning "常见坑点"
    1. **测试时忘记调用 `model.eval()`**：这会导致 BatchNorm 继续使用当前测试 batch 的统计量且 Dropout 仍在随机丢弃神经元，造成推理精度暴跌与结果不可复现。
    2. **对 LayerNorm / RMSNorm 的缩放参数 $\boldsymbol{\gamma}$ 和偏置施加 Weight Decay**：强行压缩归一化层的 $\boldsymbol{\gamma}$ 会破坏特征尺度稳定，应像上述代码一样过滤掉 1D 参数。
    3. **忽略梯度裁剪（Gradient Clipping）**：训练深层 RNN 或 Transformer 时，配合 `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` 可有效防止偶发尖峰梯度（Loss Spike）炸毁整个模型权重。

- **扩展阅读**：Ilya Loshchilov & Frank Hutter, *Decoupled Weight Decay Regularization (AdamW)* (ICLR 2019)；Biao Zhang & Rico Sennrich, *Root Mean Square Layer Normalization (RMSNorm)* (NeurIPS 2019)。

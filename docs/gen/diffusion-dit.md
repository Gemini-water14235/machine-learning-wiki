# 扩散模型与流匹配架构（DDPM / DiT / Flow Matching）

> 从 2020 年的 DDPM 到 Stable Diffusion（Latent Diffusion U-Net），再到 Sora、Stable Diffusion 3 与 Flux 全面转向 **DiT（Diffusion Transformer）+ Rectified Flow（条件流匹配）**，迭代去噪与连续速度场传输已经确立了现代视觉与视频生成的统一技术底座。

## 演进动机与瓶颈量化

1. **突破 GAN 与像素 VAE 的双难**：GAN 虽然一步生成极快，但极小极大对抗博弈极易模式坍缩（Mode Collapse），难以覆盖开放世界的多样性；扩散模型将从高斯噪声到复杂数据流形的艰难单步跳跃拆分为数百步微小条件去噪，每一步均是稳定的监督回归任务，彻底消除了对抗训练不稳定性。
2. **像素空间 $\to$ 潜空间（LDM）**：直接在 $1024\times 1024\times 3$ 像素上跑 50 步扩散耗算力极高；通过预训练 [KL-VAE](vae.md) 压缩至 $128 \times 128 \times 16$ 潜空间，把计算聚焦于感知高频语义而非人眼不可辨的像素噪声。
3. **U-Net $\to$ DiT 与 DDPM $\to$ Flow Matching**：
   - U-Net 的卷积下采样与跳跃连接难以沿用 LLM 验证成功的 **Scaling Law**；**DiT** 将去噪骨干统一为纯 Transformer，只需扩展层数与宽度即可获得平滑可预测的 FID 下降曲线；
   - DDPM 弯曲的方差保持随机微分轨迹需要 50~1000 步采样；**Rectified Flow / Flow Matching** 构造从噪声到数据的**直线常微分方程（ODE）轨迹**，仅用 10~28 步欧拉积分即可生成极高质量图像。

## 架构数据流对比（LDM U-Net vs DiT `AdaLN-Zero`）

```mermaid
flowchart TB
    subgraph UNet["Latent Diffusion U-Net (SD 1.5 / SDXL)"]
        U0["加噪潜张量 z_t<br/>(B, 4, H/8, W/8)"] --> U1["下采样 ResBlock + 时间步嵌入<br/>+ 文本 Cross-Attention"]
        U1 --> U2["中间瓶颈层<br/>Self-Attn + Cross-Attn"]
        U2 --> U3["上采样 ResBlock + Skip Concat"]
        U1 -. "多尺度跳跃连接" .-> U3
        U3 --> UOut["预测噪声 eps_theta (B, 4, H/8, W/8)"]
    end

    subgraph DiT["Diffusion Transformer (DiT / SD3 / Flux)"]
        D0["加噪潜张量 z_t<br/>(B, C, h, w)"] --> DP["Patchify (p x p)<br/>(B, N=hw/p^2, D) + 2D 位置编码"]
        TC["时间步 t + 条件 c<br/>MLP -> 6 组调制参数<br/>(gamma1, beta1, alpha1, gamma2, beta2, alpha2)"] --> DB1["AdaLN-Zero: (1+gamma1)*LN(x) + beta1"]
        DP --> DB1
        DB1 --> DMSA["Multi-Head Self-Attention<br/>x += alpha1 * MSA(...)"]
        DMSA --> DB2["AdaLN-Zero: (1+gamma2)*LN(x) + beta2"]
        TC --> DB2
        DB2 --> DMLP["Pointwise MLP<br/>x += alpha2 * MLP(...)"]
        DMLP --> DOut["最终 AdaLN + Linear Unpatchify<br/>预测速度场 v_theta (B, C, h, w)"]
    end
```

## 关键数学机制推导

### 1. DDPM：前向闭式加噪、得分等价性与 $v$-Prediction

定义前向马尔可夫加噪过程（方差调度 $0 < \beta_1 < \dots < \beta_T < 1$）：

$$
q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}\!\left(\mathbf{x}_t;\; \sqrt{1 - \beta_t}\mathbf{x}_{t-1},\; \beta_t \mathbf{I}\right)
$$

??? note "推导：任意时刻 $t$ 闭式加噪采样与简化去噪目标 $\mathcal{L}_{\mathrm{simple}}$"
    1. **前向任意步闭式核**：令 $\alpha_t = 1 - \beta_t$，$\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$。递归展开重参数化方程：

    $$
    \begin{aligned}
    \mathbf{x}_t &= \sqrt{\alpha_t}\mathbf{x}_{t-1} + \sqrt{1 - \alpha_t}\boldsymbol{\epsilon}_{t-1} \\
    &= \sqrt{\alpha_t \alpha_{t-1}}\mathbf{x}_{t-2} + \sqrt{\alpha_t(1-\alpha_{t-1})}\boldsymbol{\epsilon}_{t-2} + \sqrt{1-\alpha_t}\boldsymbol{\epsilon}_{t-1}
    \end{aligned}
    $$

    利用两个独立零均值高斯之和方差相加（$\alpha_t(1-\alpha_{t-1}) + (1-\alpha_t) = 1 - \alpha_t\alpha_{t-1}$），数学归纳立得：

    $$
    q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}\!\left(\mathbf{x}_t;\; \sqrt{\bar{\alpha}_t}\mathbf{x}_0,\; (1 - \bar{\alpha}_t)\mathbf{I}\right) \iff \mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
    $$

    训练时无需逐步迭代，直接一步采样任意 $t \in [1, T]$ 的加噪样本！

    2. **反向条件后验与简化损失**：由贝叶斯定理可得给定 $\mathbf{x}_0$ 时的精确反向条件高斯后验 $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) = \mathcal{N}(\tilde{\boldsymbol{\mu}}_t, \tilde{\beta}_t \mathbf{I})$，其均值将 $\mathbf{x}_0 = \frac{1}{\sqrt{\bar{\alpha}_t}}(\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon})$ 代入后化简为：

    $$
    \tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \boldsymbol{\epsilon}) = \frac{1}{\sqrt{\alpha_t}}\left( \mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\boldsymbol{\epsilon} \right)
    $$

    将神经网络参数化为直接预测噪声 $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$，优化变分下界（VLB）并去掉时间步依赖权重因子，即得 Ho 等人著名的简化均方目标：

    $$
    \mathcal{L}_{\mathrm{simple}}(\theta) = \mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}}\!\left[ \|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon},\; t)\|_2^2 \right]
    $$

    **3. 得分匹配等价性与 $v$-Prediction**：
    由 $\log q(\mathbf{x}_t \mid \mathbf{x}_0) = -\frac{\|\mathbf{x}_t - \sqrt{\bar{\alpha}_t}\mathbf{x}_0\|^2}{2(1-\bar{\alpha}_t)} + \text{const}$ 对 $\mathbf{x}_t$ 求梯度，得**去噪得分函数（Score Function）**：

    $$
    \nabla_{\mathbf{x}_t} \log q(\mathbf{x}_t \mid \mathbf{x}_0) = -\frac{\boldsymbol{\epsilon}}{\sqrt{1 - \bar{\alpha}_t}}
    $$

    即预测噪声严格等价于预测加噪分布的对数梯度场！而在终端 $\bar{\alpha}_T \to 0$（极低信噪比）处，$\epsilon$-预测退化为预测恒等输入 $\mathbf{x}_T \approx \boldsymbol{\epsilon}$ 失去学习信号；**$v$-Prediction** 改以单位圆正交切向量 $\mathbf{v}_t = \sqrt{\bar{\alpha}_t}\boldsymbol{\epsilon} - \sqrt{1-\bar{\alpha}_t}\mathbf{x}_0$ 为目标，在全信噪比区间保持梯度平滑稳定。

### 2. Classifier-Free Guidance（CFG）条件引导推导

如何在无需额外训练噪声图像分类器的前提下大幅提升文生图对齐度？**CFG** 在训练期以 10%~15% 概率随机丢弃条件 $c$（替换为空标签 $\varnothing$），让同一网络同时学会有条件得分与无条件得分。推理时通过贝叶斯规则构造隐式分类器梯度：

$$
\nabla_{\mathbf{x}_t} \log p(c \mid \mathbf{x}_t) = \nabla_{\mathbf{x}_t}\log p(\mathbf{x}_t \mid c) - \nabla_{\mathbf{x}_t}\log p(\mathbf{x}_t)
$$

放大该梯度 $w$ 倍对应增强后的采样分布 $\tilde{p}(\mathbf{x}_t \mid c) \propto p(\mathbf{x}_t) p(c \mid \mathbf{x}_t)^w$，代入噪声预测等价式即得工业标配引导公式：

$$
\tilde{\boldsymbol{\epsilon}}_\theta(\mathbf{x}_t, c) = \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, \varnothing) + w \left( \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, c) - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, \varnothing) \right)
$$

### 3. DiT `AdaLN-Zero` 调制机制与 Rectified Flow / Flow Matching

- **DiT `AdaLN-Zero`**：相比把时间步和文本作为普通 token 拼接（In-Context）或额外做 Cross-Attention，DiT 用一个轻量 MLP 将条件嵌入 $\mathbf{y} = \mathbf{t}_{\mathrm{emb}} + \mathbf{c}_{\mathrm{emb}}$ 回归出 6 组逐通道调制参数 $(\boldsymbol{\gamma}_1, \boldsymbol{\beta}_1, \boldsymbol{\alpha}_1, \boldsymbol{\gamma}_2, \boldsymbol{\beta}_2, \boldsymbol{\alpha}_2)$，并**把该 MLP 的最后一层线性权重与偏置严格初始化为全零**：
  - 初始时 $\boldsymbol{\gamma}_1 = \boldsymbol{\beta}_1 = \boldsymbol{\alpha}_1 = \boldsymbol{\gamma}_2 = \boldsymbol{\beta}_2 = \boldsymbol{\alpha}_2 = \mathbf{0}$，于是 $\mathbf{x} + \boldsymbol{\alpha}_1 \odot \operatorname{MSA}(\cdot) \equiv \mathbf{x}$，**整个深层 DiT 在训练第 0 步是完美的恒等映射**，显著加速百亿级视觉 Transformer 收敛！
- **条件流匹配（Conditional Flow Matching / Rectified Flow，SD3 & Flux 核心）**：
  不再构造复杂的随机微分方程，而是直接在标准高斯噪声 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与真实样本 $\mathbf{x}_1 \sim p_{\mathrm{data}}$ 之间连一条**匀速直线路径**（$t \in [0, 1]$）：

$$
\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1, \qquad \frac{\mathrm{d}\mathbf{x}_t}{\mathrm{d}t} = \mathbf{x}_1 - \mathbf{x}_0
$$

  训练神经速度场 $\mathbf{v}_\theta(\mathbf{x}_t, t)$ 最小化简单均方回归损失：

$$
\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{t, \mathbf{x}_0, \mathbf{x}_1}\!\left[ \left\| \mathbf{v}_\theta\big((1-t)\mathbf{x}_0 + t\mathbf{x}_1,\; t\big) - (\mathbf{x}_1 - \mathbf{x}_0) \right\|_2^2 \right]
$$

  理论上可证，该条件速度场的边际期望恰好生成满足连续性方程（Continuity Equation）的真实边缘概率流 ODE $\mathrm{d}\mathbf{x}_t = \mathbf{v}_\theta(\mathbf{x}_t, t)\,\mathrm{d}t$！由于传输轨迹几乎笔直，截断误差极小，仅需简单欧拉积分 $\mathbf{x}_{t+\Delta t} = \mathbf{x}_t + \Delta t \cdot \mathbf{v}_\theta(\mathbf{x}_t, t)$ 走 15~25 步即可达到传统 DDPM 数百步的画质。

## 底层算子级 PyTorch 实现

=== "DiT Block（含零初始化 AdaLN-Zero 调制机制）"

    ```python
    import torch
    import torch.nn as nn
    import torch.nn.functional as F


    def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """AdaLN 逐通道仿射调制: (1 + scale) * x + shift"""
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


    class DiTBlock(nn.Module):
        """Diffusion Transformer 核心块（AdaLN-Zero 零初始化门控残差）"""

        def __init__(self, hidden_size: int = 384, num_heads: int = 6, mlp_ratio: float = 4.0) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
            self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
            self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
            mlp_dim = int(hidden_size * mlp_ratio)
            self.mlp = nn.Sequential(
                nn.Linear(hidden_size, mlp_dim),
                nn.GELU(approximate="tanh"),
                nn.Linear(mlp_dim, hidden_size),
            )
            # AdaLN-Zero 调制分支：输出 6 组通道调制向量，末层严格全零初始化
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, 6 * hidden_size, bias=True),
            )
            nn.init.zeros_(self.adaLN_modulation[-1].weight)
            nn.init.zeros_(self.adaLN_modulation[-1].bias)

        def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            # x: (B, N, D) 潜空间 Patch 序列; c: (B, D) 时间步与条件融合向量
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                self.adaLN_modulation(c).chunk(6, dim=-1)
            )
            h1 = modulate(self.norm1(x), shift_msa, scale_msa)
            attn_out, _ = self.attn(h1, h1, h1, need_weights=False)
            x = x + gate_msa.unsqueeze(1) * attn_out

            h2 = modulate(self.norm2(x), shift_mlp, scale_mlp)
            x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
            return x


    if __name__ == "__main__":
        blk = DiTBlock(hidden_size=256, num_heads=8)
        x = torch.randn(2, 64, 256)
        c = torch.randn(2, 256)
        y = blk(x, c)
        # 验证第 0 步严格恒等映射性质
        print("Initial identity max diff:", (y - x).abs().max().item())
    ```

=== "Rectified Flow（条件流匹配训练步 + 欧拉 ODE 采样器）"

    ```python
    import torch
    import torch.nn as nn
    import torch.nn.functional as F


    def rectified_flow_loss(
        velocity_net: nn.Module, x_data: torch.Tensor, use_logit_normal: bool = True
    ) -> torch.Tensor:
        """
        Rectified Flow / Conditional Flow Matching 训练目标
        x_0 ~ N(0, I) -> x_1 = x_data, 线性路径 x_t = (1-t)*x_0 + t*x_1
        """
        B = x_data.size(0)
        x_noise = torch.randn_like(x_data)
        if use_logit_normal:
            # SD3 策略：Logit-Normal 时间步采样，把更多算力集中在中等噪声难区 t ~ 0.5
            t = torch.sigmoid(torch.randn(B, device=x_data.device))
        else:
            t = torch.rand(B, device=x_data.device)

        t_view = t.view(B, *([1] * (x_data.ndim - 1)))
        x_t = (1.0 - t_view) * x_noise + t_view * x_data
        target_v = x_data - x_noise
        pred_v = velocity_net(x_t, t)
        return F.mse_loss(pred_v, target_v)


    @torch.no_grad()
    def sample_euler_ode(
        velocity_net: nn.Module, shape: tuple[int, ...], steps: int = 20, device: str = "cpu"
    ) -> torch.Tensor:
        """基于常微分方程 dx/dt = v_theta(x_t, t) 的极简多步欧拉采样"""
        x = torch.randn(shape, device=device)
        dt = 1.0 / steps
        for i in range(steps):
            t_cur = torch.full((shape[0],), i * dt, device=device)
            v = velocity_net(x, t_cur)
            x = x + dt * v
        return x
    ```

## 扩散与流匹配代表架构横向对比

| 架构 / 范式 | 骨干网络 | 预测目标 | 典型采样步数 | 核心优势与代表系统 |
| :--- | :--- | :---: | :---: | :--- |
| **DDPM (2020)** | 像素 U-Net | $\epsilon$-prediction | 1000 步 | 奠定扩散概率基础，但像素空间算力极贵 |
| **DDIM (2020)** | 像素 / 潜空间 U-Net | $\epsilon$-prediction | 20~50 步 | 非马尔可夫确定性跳步采样，支持图像反演 |
| **LDM (SD 1.5 / SDXL)** | VAE + 潜空间 U-Net | $\epsilon$ / $v$-prediction | 20~50 步 | 潜空间大幅降算力，生态极其丰富 |
| **DiT (2023)** | VAE + `AdaLN-Zero` ViT | $\epsilon$ / $v$-prediction | 25~50 步 | 遵循 Transformer Scaling Law，统一图文/视频（Sora） |
| **Flow Matching + MMDiT** | VAE + 多模态 DiT | 直线速度场 $\mathbf{x}_1 - \mathbf{x}_0$ | **10~28 步** | 轨迹笔直少步高质量（Stable Diffusion 3 / Flux） |

## 工业训练与采样失效模式

!!! warning "典型失效模式与调优经验"
    1. **非零终端信噪比（Non-Zero Terminal SNR）缺陷**：经典线性 $\beta$ 调度在 $t=T$ 时仍有 $\bar{\alpha}_T \approx 0.004 > 0$，导致训练时 $\mathbf{x}_T$ 仍残留极微弱原图亮度均值信息，而推理从纯零均值高斯出发时，模型**永远无法生成极黑或极白画面**（画面总是发灰）。**对策**：强制重缩放调度使终端 $\mathrm{SNR}(T) = 0$ 并切换为 $v$-prediction，或直接采用终端精确为纯噪声的 **Flow Matching**。
    2. **CFG 引导尺度 $w$ 过高导致色块过饱和与伪影**：$w > 12$ 会把隐式分类器梯度推过头，使像素值触碰边界并产生“烧焦感”；工程上常使用动态阈值截断（Dynamic Thresholding）或 **CFG Rescale** 将引导后输出标准差拉回有条件输出标准差。
    3. **均匀时间步采样效率低**：在 Flow Matching 中，$t \approx 0$（纯噪）和 $t \approx 1$（近乎干净）的回归非常容易，真正决定全局结构与细节的关键区间在 $t \in [0.2, 0.8]$；采用 SD3 的 **Logit-Normal 分布**集中采样中间时间步，可显著加快收敛并提升图文一致性。

- **扩展阅读**：Jonathan Ho et al., *Denoising Diffusion Probabilistic Models* (NeurIPS 2020)；William Peebles & Saining Xie, *Scalable Diffusion Models with Transformers (DiT)* (ICCV 2023)；Yaron Lipman et al., *Flow Matching for Generative Modeling* (ICLR 2023)；Patrick Esser et al., *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (SD3)* (ICML 2024)。

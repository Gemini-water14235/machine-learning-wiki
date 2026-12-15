# 变分自编码器架构（VAE / $\beta$-VAE / VQ-VAE）

> 在现代多模态与文生图系统中，直接对高分辨率像素运行扩散模型或自回归模型算力过于庞大。**变分自编码器（VAE）**与**向量量化变分自编码器（VQ-VAE）**分别承担着现代视觉生成底座的两大基石角色：**连续潜空间压缩器**（Stable Diffusion / DiT / Sora 的前置编解码器）与**离散视觉 Tokenizer**。

## 演进动机与瓶颈量化

1. **普通自编码器（Autoencoder）的“空洞”瓶颈**：确定性自编码器仅最小化重构误差 $\|\mathbf{x} - g(f(\mathbf{x}))\|_2^2$，编码器可以把训练样本任意映射到隐空间中互不相连的离散孤点。若从隐空间随机采样 $\mathbf{z}$ 送入解码器，极大概率落入未训练过的空白区域，生成毫无意义的乱码。
2. **边缘似然与真实后验的不可解积分**：在概率隐变量模型 $p_\theta(\mathbf{x}) = \int p_\theta(\mathbf{x} \mid \mathbf{z}) p(\mathbf{z}) \,\mathrm{d}\mathbf{z}$ 中，当解码器 $p_\theta(\mathbf{x} \mid \mathbf{z})$ 为深度神经网络时，高维积分完全无解析解，进而导致真实后验 $p_\theta(\mathbf{z} \mid \mathbf{x}) = \frac{p_\theta(\mathbf{x}\mid\mathbf{z})p(\mathbf{z})}{p_\theta(\mathbf{x})}$ 无法计算，传统 EM 算法失效。
3. **连续高斯的模糊缺陷与离散化需求**：高斯 VAE 隐含像素级各向同性高斯重构假设（对应 MSE 损失），常导致生成图像边缘偏模糊；而自回归视觉模型需要离散 Token 词表，催生了 **VQ-VAE**。

## 架构数据流与张量维度对比

```mermaid
flowchart LR
    subgraph GVAE["连续高斯 VAE (重参数化路径)"]
        X1["输入 x (B, C, H, W)"] --> E1["编码器 q_phi(z|x)"]
        E1 --> MU["mu (B, d_z)"]
        E1 --> LV["log_var (B, d_z)"]
        EPS["eps ~ N(0, I)"] --> RP["重参数化<br/>z = mu + sigma * eps<br/>(梯度可穿透至 mu, sigma)"]
        MU --> RP
        LV --> RP
        RP --> D1["解码器 p_theta(x|z)"]
        D1 --> XH1["重构 x_hat (B, C, H, W)"]
    end

    subgraph VQVAE["离散 VQ-VAE (码本量化 + 直通梯度 STE)"]
        X2["输入 x (B, C, H, W)"] --> E2["编码器 -> z_e<br/>(B, D, h, w)"]
        E2 --> NN["最近邻查表<br/>k = argmin ||z_e - e_j||^2<br/>码本 E: (K, D)"]
        NN --> STE["直通估计器 STE<br/>z_q = z_e + sg(e_k - z_e)<br/>反向梯度直接复制回 z_e"]
        STE --> D2["解码器 -> x_hat"]
    end
```

- **压缩比核算（以 LDM 标准 `f8` KL-VAE 为例）**：输入 $512 \times 512 \times 3$ 图像（$786{,}432$ 标量）经下采样 $8\times$ 编码为 $64 \times 64 \times 4$（SD1.5）或 $64 \times 64 \times 16$（SD3/Flux）连续潜张量，单步空间元素压缩 **$48\times \sim 12\times$**，使后续 DiT 注意力复杂度直接下降 $8^4 = 4096\times$！

## 关键数学机制推导

### 1. 证据下界（ELBO）精确分解与 $\beta$-VAE 权衡

引入可学习的变分推断网络（编码器）$q_\phi(\mathbf{z} \mid \mathbf{x})$ 近似不可解的真实后验 $p_\theta(\mathbf{z} \mid \mathbf{x})$。

??? note "推导：ELBO 恒等式分解与 $\beta$-VAE 信息瓶颈"
    对任意密度 $q_\phi(\mathbf{z} \mid \mathbf{x})$，对数边缘似然 $\log p_\theta(\mathbf{x})$ 可精确恒等展开为：

    $$
    \begin{aligned}
    \log p_\theta(\mathbf{x})
    &= \mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}\!\left[ \log \frac{p_\theta(\mathbf{x}, \mathbf{z})}{p_\theta(\mathbf{z} \mid \mathbf{x})} \right] \\
    &= \mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}\!\left[ \log \frac{p_\theta(\mathbf{x}, \mathbf{z})}{q_\phi(\mathbf{z} \mid \mathbf{x})} \right] + \mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}\!\left[ \log \frac{q_\phi(\mathbf{z} \mid \mathbf{x})}{p_\theta(\mathbf{z} \mid \mathbf{x})} \right] \\
    &= \underbrace{\mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}[\log p_\theta(\mathbf{x} \mid \mathbf{z})] - D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z} \mid \mathbf{x}) \,\|\, p(\mathbf{z})\right)}_{\mathrm{ELBO}(\theta, \phi; \mathbf{x})} + \underbrace{D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z} \mid \mathbf{x}) \,\|\, p_\theta(\mathbf{z} \mid \mathbf{x})\right)}_{\ge\, 0}
    \end{aligned}
    $$

    由于 KL 散度非负，最大化 **ELBO** 同时达到两个目标：既推高数据的真实对数似然 $\log p_\theta(\mathbf{x})$，又把变分后验 $q_\phi(\mathbf{z}\mid\mathbf{x})$ 紧紧拉向真实后验 $p_\theta(\mathbf{z}\mid\mathbf{x})$！

    在 **$\beta$-VAE** 中引入权重 $\beta > 0$ 调节两项平衡：

    $$
    \mathcal{L}_{\beta\text{-VAE}} = -\mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}[\log p_\theta(\mathbf{x} \mid \mathbf{z})] + \beta \cdot D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z} \mid \mathbf{x}) \,\|\, p(\mathbf{z})\right)
    $$

    - 第一项是**失真度（Distortion / 重构损失）**，要求 $\mathbf{z}$ 尽可能保留重建 $\mathbf{x}$ 的信息；
    - 第二项是**码率（Rate / 信息容量上限）**，限制 $\mathbf{z}$ 向后验传递的互信息比特数。增大 $\beta$ 迫使潜变量各维度相互独立（解耦表示），但会牺牲重构保真度；在 Latent Diffusion 的 KL-VAE 中常取极小 $\beta \sim 10^{-6}$ 并辅以感知损失（LPIPS）与 PatchGAN 判别器换取极高像素重构锐度。

### 2. 对角高斯 KL 散度的闭式积分推导

设先验 $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$，变分后验 $q_\phi(\mathbf{z}\mid\mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2))$。

??? note "推导：多元对角高斯与标准正态分布的闭式 KL 公式"
    因各维度独立，总 KL 等于各一维高斯 KL 之和。对单个维度 $q(z) = \mathcal{N}(\mu, \sigma^2)$ 与 $p(z) = \mathcal{N}(0, 1)$：

    $$
    D_{\mathrm{KL}}(q \| p) = \int q(z) \ln \frac{\frac{1}{\sqrt{2\pi}\sigma}\exp\!\left(-\frac{(z-\mu)^2}{2\sigma^2}\right)}{\frac{1}{\sqrt{2\pi}}\exp\!\left(-\frac{z^2}{2}\right)} \,\mathrm{d}z
    = \mathbb{E}_{q}\!\left[ -\ln \sigma - \frac{(z - \mu)^2}{2\sigma^2} + \frac{z^2}{2} \right]
    $$

    代入高斯二阶矩 $\mathbb{E}_q[(z-\mu)^2] = \sigma^2$ 与 $\mathbb{E}_q[z^2] = \operatorname{Var}(z) + (\mathbb{E}[z])^2 = \sigma^2 + \mu^2$：

    $$
    D_{\mathrm{KL}}(q \| p) = -\ln \sigma - \frac{1}{2} + \frac{\sigma^2 + \mu^2}{2} = \frac{1}{2}\left(\mu^2 + \sigma^2 - \ln \sigma^2 - 1\right)
    $$

    对 $d$ 维求和即得无需蒙特卡洛采样的零方差闭式解：

    $$
    D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z}\mid\mathbf{x}) \,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I})\right) = \frac{1}{2} \sum_{j=1}^{d} \left( \mu_j^2 + \sigma_j^2 - \log \sigma_j^2 - 1 \right)
    $$

    工程中编码器直接输出 `log_var` $= \log \sigma_j^2$ 以确保 $\sigma_j^2 = \exp(\text{log\_var}_j) > 0$ 且数值稳定。

### 3. 重参数化技巧与 VQ-VAE 直通估计器（STE）

- **重参数化技巧（Reparameterization Trick）**：直接对随机节点 $\mathbf{z} \sim q_\phi(\mathbf{z}\mid\mathbf{x})$ 求期望梯度 $\nabla_\phi \mathbb{E}_{q_\phi}[f(\mathbf{z})]$ 只能用高方差的 REINFORCE 得分函数估计器；将随机性剥离到独立外源噪声 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 上，写作确定性可微变换 $\mathbf{z} = \boldsymbol{\mu}_\phi(\mathbf{x}) + \boldsymbol{\sigma}_\phi(\mathbf{x}) \odot \boldsymbol{\epsilon}$，反向传播即可直接用链式法则低方差求导！
- **VQ-VAE 离散量化与三项损失**：码本 $\mathbf{E} = [\mathbf{e}_1, \dots, \mathbf{e}_K] \in \mathbb{R}^{K \times D}$ 执行不可微的 $\arg\min$ 查找：$k = \arg\min_j \|\mathbf{z}_e - \mathbf{e}_j\|_2^2$，$\mathbf{z}_q = \mathbf{e}_k$。VQ-VAE 用 **Straight-Through Estimator（STE）**在反向传播时将解码器输入梯度 $\frac{\partial \mathcal{L}}{\partial \mathbf{z}_q}$ 原样复制给编码器输出 $\mathbf{z}_e$，总目标由三项构成（`sg` 表示停止梯度 `detach()`）：

$$
\mathcal{L}_{\mathrm{VQ}} = \underbrace{\|\mathbf{x} - D(\mathbf{z}_e + \operatorname{sg}[\mathbf{z}_q - \mathbf{z}_e])\|_2^2}_{\text{重构损失 (经 STE 更新编码器与解码器)}} + \underbrace{\|\operatorname{sg}[\mathbf{z}_e] - \mathbf{z}_q\|_2^2}_{\text{Codebook 损失 (拉近码本)}} + \underbrace{\beta \|\mathbf{z}_e - \operatorname{sg}[\mathbf{z}_q]\|_2^2}_{\text{Commitment 损失 (防止编码器飘散)}}
$$

## 底层算子级 PyTorch 实现（GaussianVAE + VQ-VAE 量化器）

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianVAE(nn.Module):
    """标准连续高斯 VAE（演示重参数化与闭式 KL 损失）"""

    def __init__(self, d_in: int = 784, d_hidden: int = 256, d_latent: int = 32) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d_hidden), nn.SiLU(), nn.Linear(d_hidden, d_hidden), nn.SiLU())
        self.fc_mu = nn.Linear(d_hidden, d_latent)
        self.fc_logvar = nn.Linear(d_hidden, d_latent)
        self.dec = nn.Sequential(nn.Linear(d_latent, d_hidden), nn.SiLU(), nn.Linear(d_hidden, d_in))

    def forward(self, x: torch.Tensor, beta: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(-10.0, 10.0)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)                   # Reparameterization Trick
        x_hat = self.dec(z)

        recon_loss = F.mse_loss(x_hat, x, reduction="sum") / x.size(0)
        kl_loss = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
        return x_hat, recon_loss + beta * kl_loss, kl_loss


class VectorQuantizerSTE(nn.Module):
    """VQ-VAE 核心离散量化算子（最近邻码本查找 + STE + 码本困惑度监控）"""

    def __init__(self, num_embeddings: int = 512, embedding_dim: int = 64, commitment_beta: float = 0.25) -> None:
        super().__init__()
        self.K = num_embeddings
        self.D = embedding_dim
        self.beta = commitment_beta
        self.codebook = nn.Embedding(self.K, self.D)
        nn.init.uniform_(self.codebook.weight, -1.0 / self.K, 1.0 / self.K)

    def forward(self, z_e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # z_e: (B, D, H, W)
        z_perm = z_e.permute(0, 2, 3, 1).contiguous()          # (B, H, W, D)
        flat_z = z_perm.view(-1, self.D)                       # (N, D)

        # 高效欧氏距离平方展开: ||z - e||^2 = ||z||^2 + ||e||^2 - 2 z e^T
        e_w = self.codebook.weight                             # (K, D)
        dists = (
            flat_z.pow(2).sum(dim=1, keepdim=True)
            + e_w.pow(2).sum(dim=1).unsqueeze(0)
            - 2.0 * (flat_z @ e_w.t())
        )
        indices = torch.argmin(dists, dim=1)                   # (N,)
        z_q = self.codebook(indices).view(z_perm.shape)

        # VQ 三项损失中的 Codebook 损失与 Commitment 损失
        codebook_loss = F.mse_loss(z_q, z_perm.detach())
        commitment_loss = F.mse_loss(z_perm, z_q.detach())
        vq_loss = codebook_loss + self.beta * commitment_loss

        # Straight-Through Estimator: 前向取 z_q，反向梯度直通回 z_perm
        z_q_ste = z_perm + (z_q - z_perm).detach()
        z_q_ste = z_q_ste.permute(0, 3, 1, 2).contiguous()

        # 计算码本利用率困惑度 Perplexity = exp(H(usage))，理想值接近 K
        one_hot = F.one_hot(indices, num_classes=self.K).float()
        avg_probs = one_hot.mean(dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
        return z_q_ste, vq_loss, perplexity


if __name__ == "__main__":
    vae = GaussianVAE()
    _, loss, kl = vae(torch.randn(8, 784))
    print(f"GaussianVAE total={loss.item():.2f}, kl={kl.item():.2f}")

    vq = VectorQuantizerSTE(num_embeddings=256, embedding_dim=64)
    zq, vq_loss, ppl = vq(torch.randn(4, 64, 16, 16))
    print(f"VQ-VAE out={tuple(zq.shape)}, vq_loss={vq_loss.item():.4f}, perplexity={ppl.item():.1f}")
```

## 自编码器家族横向对比

| 架构 | 隐空间形态 | 正则化机制 | 重构清晰度 | 典型用途 |
| :--- | :---: | :--- | :---: | :--- |
| **普通 AE** | 连续确定性 | 无 | 高 | 数据压缩、去噪（不可直接随机采样） |
| **VAE** | 连续概率分布 | 闭式高斯 KL 散度 | 中（MSE 偏糊） | 生成建模基础、Latent Diffusion 潜空间压缩 |
| **$\beta$-VAE** | 连续解耦分布 | $\beta \cdot D_{\mathrm{KL}}$ 信息瓶颈 | 低~中 | 可解释解耦表示学习 |
| **VQ-VAE / VQGAN** | 离散码本索引 | 量化承诺 + LPIPS + 对抗损失 | **极高** | 视觉自回归生成（Chameleon / VAR）、音频 Codec |

## 工业训练失效模式与治理对策

!!! warning "典型失效模式与排查清单"
    1. **后验坍缩（Posterior Collapse）**：当解码器表达力过强（尤其是自回归像素/文本解码器）时，模型走捷径直接把 $q_\phi(\mathbf{z}\mid\mathbf{x})$ 推向先验 $p(\mathbf{z})$ 使 $D_{\mathrm{KL}} \to 0$，完全无视潜变量 $\mathbf{z}$。**对策**：训练初期采用 **KL Annealing**（将 $\beta$ 从 $0$ 线性/周期性升至目标值），或 **Free Bits**（对每维设最小 KL 下限 $\max(\lambda_{\mathrm{free}}, D_{\mathrm{KL}, j})$）。
    2. **VQ-VAE 码本坍缩（Codebook Collapse / Dead Codes）**：训练若干步后仅有极少数码本向量被频繁命中，其余 90%+ 码本再也不收到梯度而彻底死亡（表现为 `perplexity` 暴跌）。**对策**：采用 **EMA 滑动平均更新码本**（替代梯度下降）、定期用当前 batch 中高误差编码向量重启死码本、对编码与码本施加 $L_2$ 归一化（余弦相似度查找），或升级为无码本崩溃的 **FSQ（Finite Scalar Quantization）**。
    3. **Latent Diffusion VAE 缩放因子校准**：训练 LDM / DiT 时，VAE 潜空间的标准差可能偏离 $1.0$（破坏扩散加噪调度）；必须在训练集上统计潜变量全局标准差并乘以缩放系数 `scaling_factor = 1 / std(z)`（如 SD1.5 的 `0.18215`）。

- **扩展阅读**：Diederik P. Kingma & Max Welling, *Auto-Encoding Variational Bayes* (ICLR 2014)；Aaron van den Oord et al., *Neural Discrete Representation Learning (VQ-VAE)* (NeurIPS 2017)；Fabian Mentzer et al., *Finite Scalar Quantization (FSQ)* (ICLR 2024)。

# 生成式模型

判别式模型（Discriminative Models）学习条件分布 $p(y \mid \mathbf{x})$，而**生成式模型（Generative Models）**致力于建模数据的真实概率分布 $p_{\mathrm{data}}(\mathbf{x})$（或条件分布 $p(\mathbf{x} \mid c)$），从而能够从高维流形中采样生成全新的图像、视频、音频、文本或分子结构。

## 板块目录

<div class="grid cards" markdown>

-   :material-vector-curve:{ .lg .middle } **变分自编码器架构（VAE / $\beta$-VAE / VQ-VAE）**

    ---

    ELBO 变分下界完整推导、闭式高斯 KL 散度、重参数化技巧与离散码本 VQ-VAE 直通估计器（STE），以及后验/码本坍缩治理。

    [:octicons-arrow-right-24: 进入 VAE / VQ-VAE 架构](vae.md)

-   :material-creation:{ .lg .middle } **扩散模型与流匹配架构（DDPM / DiT / Flow Matching）**

    ---

    DDPM 前向闭式核与得分匹配、Latent Diffusion U-Net 到 DiT（`AdaLN-Zero`）骨干演进、CFG 引导及 Rectified Flow 常微分流匹配。

    [:octicons-arrow-right-24: 进入 Diffusion / DiT / Flow Matching](diffusion-dit.md)

</div>

## 现代生成式模型四大范式谱系

```mermaid
flowchart TB
    Root["生成式建模核心目标<br/>学习 p_theta(x) 逼近 p_data(x)"] --> AR["1. 自回归模型 (AR)<br/>链式分解 prod p(x_t | x_<t)<br/>代表: GPT / LLaMA / VAR"]
    Root --> LV["2. 隐变量变分模型 (VAE / VQ-VAE)<br/>最大化证据下界 ELBO<br/>视觉潜空间压缩基石"]
    Root --> ADV["3. 隐式对抗模型 (GAN)<br/>极小极大博弈逼近 JS/Wasserstein 散度<br/>单步极速采样但易模式坍缩"]
    Root --> SDE["4. 扩散与流匹配模型<br/>(DDPM / DiT / Flow Matching)<br/>多步去噪 SDE 或直线速度场 ODE"]
    LV -. "提供高效潜空间压缩<br/>(H,W,3) -> (H/8,W/8,C)" .-> SDE
    LV -. "提供离散视觉 Token<br/>VQ-VAE / FSQ" .-> AR
```

## 生成三难困境（Generative Trilemma）全景对比

| 生成范式 | 精确/下界似然 | 样本质量 | 模式覆盖（多样性） | 采样速度 | 核心工业定位 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **自回归（Autoregressive）** | 精确对数似然 | 极高 | 极高 | 慢（逐 Token 串行） | 文本 LLM、代码与离散多模态统一生成 |
| **VAE / VQ-VAE** | 变分下界（ELBO） | 中（连续像素偏糊） | 高 | **极快（单步）** | **视觉 Tokenizer / 潜空间压缩器**（LDM 与多模态底座） |
| **GAN** | 无显式似然 | 高 | 低（易 Mode Collapse） | **极快（单步）** | 实时超分、视频增强、作为 VAE/扩散蒸馏的对抗判别损失 |
| **DDPM / DiT / Flow Matching** | 变分下界 / 连续似然 ODE | **极高（SOTA）** | **极高** | 中（Flow Matching 已压至 10~20 步） | 图像/视频/3D/蛋白质生成绝对主流（SD3 / Flux / Sora / Veo） |

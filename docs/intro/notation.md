# 数学符号约定

为确保全站所有词条在公式推导与维度对齐上保持一致，ML Wiki 统一采用以下主流机器学习文献（如 *Deep Learning*、*PRML*、*ESL*）的记号约定。

## 标量、向量、矩阵与张量

| 符号 | 含义 | 说明 |
| :--- | :--- | :--- |
| $a, x, \lambda$ | 标量（Scalar） | 斜体小写字母或希腊字母 |
| $\mathbf{x}, \mathbf{w}, \boldsymbol{\theta}$ | 列向量（Column Vector） | 粗体小写字母，默认均为列向量 $\mathbf{x} \in \mathbb{R}^d$ |
| $\mathbf{x}^\top$ | 行向量（Row Vector） | 列向量的转置，$\mathbf{x}^\top \in \mathbb{R}^{1 \times d}$ |
| $\mathbf{X}, \mathbf{W}, \mathbf{\Sigma}$ | 矩阵（Matrix） | 粗体大写字母，如设计矩阵 $\mathbf{X} \in \mathbb{R}^{n \times d}$ |
| $\mathbf{I}$ 或 $\mathbf{I}_d$ | 单位矩阵（Identity Matrix） | $d \times d$ 对角线全为 $1$ 的方阵 |
| $X_{ij}$ 或 $[\mathbf{X}]_{ij}$ | 矩阵元素 | 矩阵 $\mathbf{X}$ 第 $i$ 行第 $j$ 列的元素 |
| $\mathbf{x}^{(i)}, y^{(i)}$ | 第 $i$ 个样本与标签 | 上标括号表示样本索引（$i = 1, \dots, n$），以区别于幂次 |
| $x_j$ | 向量的第 $j$ 个分量 | 下标表示特征维度索引（$j = 1, \dots, d$） |

## 数据集与模型参数

| 符号 | 含义 |
| :--- | :--- |
| $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^{n}$ | 包含 $n$ 个样本的监督学习数据集 |
| $n$（或 $N, m$） | 样本总数（Batch 中常用 $B$ 表示批大小） |
| $d$ | 输入特征维度（`d_model` 常用于 Transformer 隐藏维） |
| $K$（或 $C$） | 分类任务的类别总数 |
| $\hat{y} = f(\mathbf{x}; \boldsymbol{\theta})$ | 参数为 $\boldsymbol{\theta}$ 的模型对样本 $\mathbf{x}$ 的预测输出 |
| $\mathcal{L}(\boldsymbol{\theta})$ 或 $J(\boldsymbol{\theta})$ | 经验风险 / 目标损失函数 |
| $\eta$ 或 $\alpha$ | 学习率（Learning Rate） |
| $\lambda$ | 正则化系数（Weight Decay / Penalty Coefficient） |

## 范数、内积与矩阵运算

| 符号 | 表达式 / 含义 |
| :--- | :--- |
| $\langle \mathbf{u}, \mathbf{v} \rangle$ 或 $\mathbf{u}^\top \mathbf{v}$ | 欧氏内积 $\sum_{j=1}^{d} u_j v_j$ |
| $\|\mathbf{x}\|_p$ | $L_p$ 范数 $\left(\sum_{j=1}^d |x_j|^p\right)^{1/p}$；无下标 $\|\mathbf{x}\|$ 默认指欧氏 $L_2$ 范数 |
| $\|\mathbf{A}\|_F$ | Frobenius 范数 $\sqrt{\sum_{i,j} A_{ij}^2} = \sqrt{\operatorname{tr}(\mathbf{A}^\top \mathbf{A})}$ |
| $\mathbf{A} \odot \mathbf{B}$ | Hadamard 积（逐元素相乘） |
| $\operatorname{tr}(\mathbf{A})$ | 方阵 $\mathbf{A}$ 的迹（对角线元素之和） |
| $\det(\mathbf{A})$ 或 $|\mathbf{A}|$ | 方阵 $\mathbf{A}$ 的行列式 |
| $\mathbf{A} \succeq 0$ | 对称矩阵 $\mathbf{A}$ 为半正定矩阵（对任意 $\mathbf{v}$，$\mathbf{v}^\top \mathbf{A} \mathbf{v} \ge 0$） |

## 微积分与概率统计

| 符号 | 含义 |
| :--- | :--- |
| $\nabla_{\mathbf{x}} f(\mathbf{x})$ | 标量函数 $f$ 对列向量 $\mathbf{x}$ 的梯度，采用**分母布局**，与 $\mathbf{x}$ 同维（列向量） |
| $\mathbf{H}_f(\mathbf{x}) = \nabla^2_{\mathbf{x}} f(\mathbf{x})$ | Hessian 矩阵，$[\mathbf{H}]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$ |
| $P(X = x)$ / $p(x)$ | 离散随机变量的概率质量函数（PMF）/ 连续随机变量的概率密度函数（PDF） |
| $\mathbb{E}_{x \sim p}[g(x)]$ | 随机变量 $x$ 服从分布 $p$ 时 $g(x)$ 的数学期望 |
| $\operatorname{Var}(X), \operatorname{Cov}(\mathbf{x})$ | 方差与协方差矩阵 |
| $\mathcal{N}(\boldsymbol{\mu}, \mathbf{\Sigma})$ | 均值为 $\boldsymbol{\mu}$、协方差矩阵为 $\mathbf{\Sigma}$ 的多元高斯分布 |
| $H(P), H(P, Q), D_{\mathrm{KL}}(P \| Q)$ | 信息熵、交叉熵与 KL 散度 |
| $\mathbb{I}[\text{cond}]$ | 指示函数：条件为真时取 $1$，否则取 $0$ |

!!! note "关于矩阵求导布局"
    机器学习中标量损失 $\mathcal{L}$ 对参数向量 $\mathbf{w}$ 或参数矩阵 $\mathbf{W}$ 求导时，本站一律采用**分母布局（Denominator Layout）**：即 $\frac{\partial \mathcal{L}}{\partial \mathbf{w}}$ 与 $\mathbf{w}$ 形状完全相同，$\frac{\partial \mathcal{L}}{\partial \mathbf{W}}$ 与 $\mathbf{W}$ 形状完全相同。这与 PyTorch / JAX 中 `param.grad.shape == param.shape` 的工程实现完全一致。

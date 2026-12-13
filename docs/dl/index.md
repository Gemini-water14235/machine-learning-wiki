# 深度学习

深度学习通过堆叠多层可微非线性变换，将传统机器学习中依赖人工设计的“特征工程”转化为端到端的**表示学习（Representation Learning）**，在计算机视觉、自然语言处理与多模态任务中取得了突破性进展。

## 模块目录

<div class="grid cards" markdown>

-   **神经网络与反向传播**

    ---

    多层感知机、现代激活函数（ReLU / GELU / SwiGLU）、计算图与反向模式自动微分，以及梯度消失/爆炸。

    [:octicons-arrow-right-24: 阅读全文](backprop.md)

-   **优化器与正则化**

    ---

    Momentum、RMSProp、Adam 与 AdamW 解耦权重衰减，BatchNorm / LayerNorm / RMSNorm 与 Dropout。

    [:octicons-arrow-right-24: 阅读全文](optimizers-regularization.md)

-   **卷积神经网络（CNN）**

    ---

    卷积与池化运算、感受野计算公式、LeNet 到 ResNet 残差连接的演进逻辑与 PyTorch 实现。

    [:octicons-arrow-right-24: 阅读全文](cnn.md)

-   **注意力机制与 Transformer**

    ---

    从 RNN 瓶颈到缩放点积注意力、多头注意力、正弦与旋转位置编码（RoPE）及完整架构剖析。

    [:octicons-arrow-right-24: 阅读全文](transformer.md)

</div>

## 深度模型演进主线

```mermaid
flowchart LR
    MLP["MLP & 反向传播<br/>通用函数逼近"] --> CNN["CNN & ResNet<br/>局部平移不变性 + 残差"]
    MLP --> RNN["RNN / LSTM<br/>循环状态建模序列"]
    RNN --> ATTN["Attention 机制<br/>消除长距离信息瓶颈"]
    ATTN --> TRANS["Transformer<br/>全并行自注意力基座"]
    CNN --> VIT["ViT / 多模态<br/>统一架构融合"]
    TRANS --> VIT
```

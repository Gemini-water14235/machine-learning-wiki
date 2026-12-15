# ML Wiki — 机器学习与深度学习知识百科

参考 [OI Wiki](https://oi-wiki.org/) 的文档组织与阅读体验，基于 **MkDocs + Material for MkDocs** 构建的开源中文机器学习知识百科，涵盖数学基础、经典机器学习、深度学习与评估工程实践。

## 特性

- **OI Wiki 式百科体验**：顶部模块导航、左侧多级折叠知识树、右侧页内目录、中英文全文检索与明暗双色主题切换。
- **完整数学排版**：基于 `pymdownx.arithmatex` 与 MathJax v3，完整支持行内公式、多行推导、定理/证明折叠块与公式防溢出滚动。
- **理论与代码并重**：核心词条同时提供直观解释、严谨推导、Python（NumPy / scikit-learn / PyTorch）最小可运行示例及常见面试/工程坑点。
- **自动化部署**：通过 GitHub Actions 在每次推送 `main` 分支后自动执行 `mkdocs build --strict` 并发布至 GitHub Pages。

## 本地开发与预览

### 1. 创建虚拟环境并安装依赖

使用 `uv`（推荐）：

```bash
uv venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

uv pip install -r requirements.txt
```

或使用标准 `pip`：

```bash
python -m venv .venv
pip install -r requirements.txt
```

### 2. 启动本地实时预览

```bash
mkdocs serve
```

浏览器访问 `http://127.0.0.1:8000` 即可实时预览修改。

### 3. 严格模式构建校验

提交或新增词条前，请确保严格模式构建零警告通过：

```bash
mkdocs build --strict
```

## 目录结构

```text
.
├── .github/workflows/deploy.yml   # GitHub Pages 自动构建与部署工作流
├── docs/
│   ├── index.md                   # 百科首页
│   ├── intro/                     # 学习路线与数学符号约定
│   ├── math/                      # 数学基础（线代、概率、信息论、最优化）
│   ├── ml/                        # 经典机器学习（线性/逻辑回归、树与 GBDT 工业架构、SVM、聚类降维）
│   ├── dl/                        # 深度学习（基础训练、视觉骨干/GNN、LLM 谱系/MLA/MoE/Mamba）
│   ├── gen/                       # 生成式模型（VAE/VQ-VAE、扩散模型/DiT/Flow Matching）
│   ├── practice/                  # 评估与工程实践（偏差方差、指标交叉验证、特征工程）
│   ├── javascripts/mathjax.js     # MathJax v3 配置（兼容 navigation.instant）
│   └── stylesheets/extra.css      # 自定义学术排版与卡片样式
├── mkdocs.yml                     # MkDocs Material 核心配置
└── requirements.txt               # Python 依赖清单
```

## 新增词条规范

1. 在 `docs/<模块>/` 下新建 Markdown 文件，并在 `mkdocs.yml` 的 `nav` 对应位置注册。
2. 建议沿用统一结构：`概念与直观理解 → 数学原理与推导 → 算法流程与 Python 示例 → 优缺点与适用场景 → 常见坑点与扩展阅读`。
3. 数学公式统一使用 `$...$`（行内）与 `$$...$$`（块级，前后空行），推导过程可使用 `??? note "详细推导"` 折叠块保持主线清晰。
4. 本地运行 `mkdocs build --strict` 校验无断链与格式警告后提交推送即可自动上线。

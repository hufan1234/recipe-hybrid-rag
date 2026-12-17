# Recipe Hybrid RAG：食谱混合检索与问答系统（改进与评测版）

基于 [Datawhale All-in-RAG](https://github.com/datawhalechina/all-in-rag) 第八章项目原型与 [HowToCook](https://github.com/Anduin2017/HowToCook) 菜谱知识库（323 篇 Markdown 食谱、1764 个结构化文本块）进行工程化重构与算法优化，并配套完整的 **60 条检索消融实验** 与 **16 条端到端 LLM-as-a-Judge 生成评测体系**。

---

## 一、核心工程改进点

针对原原型系统的真实瓶颈，逐层实施了以下可配置消融的改进（可通过 `python main.py --baseline` 随时切换回原始基线对照）：

1. **上下文增强分块（Contextual Chunking）与分类补全**（[`rag_modules/data_preparation.py`](./rag_modules/data_preparation.py)）
   - 原按 Markdown 标题切分后，**74.8%（1320/1764）** 的子块（原料、用量、操作等）不含菜名与分类信息；同时 `semi-finished` 目录下的 11 道半成品菜谱缺少映射落入“其他”。
   - 补充 `'semi-finished': '半成品'` 映射，并在子块头部注入 `[菜品: ... | 分类: ... | 难度: ... | 章节: ...]` 结构化上下文前缀，将实体信息联合编码进 Dense 向量与 BM25 词袋中。
2. **索引指纹校验（Index Fingerprint Guard）**（[`rag_modules/index_construction.py`](./rag_modules/index_construction.py)）
   - 保存/加载本地 FAISS 索引时同步校验 `index_meta.json`（含 `embedding_model` 与 `enable_contextual_chunking`），配置变化时自动重建，避免脏缓存与分块错配。
3. **扩大粗排召回（Recall@20）+ BM25 清洗 + 元数据前置过滤**（[`rag_modules/retrieval_optimization.py`](./rag_modules/retrieval_optimization.py)）
   - 将两路召回 `recall_k` 由 `5` 扩大至 `20`；使用正则清洗 Markdown 标点与停用词以提升 BM25 信噪比。
   - 将元数据过滤从“低效后置过滤”升级为 **FAISS callable 过滤 + 缓存式预过滤 BM25**，并使用确定性内容哈希进行 RRF 去重与文档浅拷贝，避免跨查询污染共享 `metadata`。
4. **Stage-2 Cross-Encoder 精排（CUDA / CPU 自适应）**（[`rag_modules/retrieval_optimization.py`](./rag_modules/retrieval_optimization.py)）
   - 引入 `BAAI/bge-reranker-base` 对 RRF 融合后的 Top-15 候选做细粒度交互打分与 Sigmoid 归一化，支持自动检测 `cuda` / `cpu` 运行。
5. **分数感知父文档聚合（Score-Aware Parent Ranking）**（[`rag_modules/data_preparation.py`](./rag_modules/data_preparation.py)）
   - 由单纯按命中子块数排序升级为融合子块最高相关性得分（`rerank_score` / `rrf_score`）与命中次数的加权排序，避免多块弱相关菜谱反超单块精准命中菜谱。
6. **长菜谱上下文截断保护 & LLM 路由兼容**（[`rag_modules/generation_integration.py`](./rag_modules/generation_integration.py)）
   - 修复原 `_build_context(max_length=2000)` 遇到超长菜谱（如 `戚风蛋糕` 2931 字、`牛排` 2727 字）直接 `break` 返回空上下文导致幻觉的问题：默认预算扩至 `4000`，首篇超长时截断保留正文。
   - 使用 OpenAI 兼容接口封装 `ChatOpenAI`，优先调用 `AiHubMix_API_KEY` 免费模型，检测到额度受限或不可用时自动回退至 `DEEPSEEK_API_KEY`（`deepseek-chat`）。

---

## 二、实验结果对比（CPU & GPU）

### 1. 检索阶段消融实验（60 条中文真实查询，父文档粒度）

数据集涵盖 4 类典型场景各 15 条：`detail`（详细教程）、`ingredient_step`（原料/步骤细节）、`semantic_recommend`（按食材/厨具语义推荐）、`metadata_filter`（分类/难度过滤）。完整记录见 [`evaluation/EXPERIMENT_REPORT.md`](./evaluation/EXPERIMENT_REPORT.md)。

| 配置 | 运行设备 | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR@5 | nDCG@3 | nDCG@5 | FilterMatch@3 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Dense-Only (Baseline) | CPU | 0.7667 | 0.9167 | 0.9167 | 0.7133 | 0.8389 | 0.7946 | 0.7628 | 0.7778 | 5.6 |
| 2. BM25-Only (Baseline) | CPU | 0.6833 | 0.8667 | 0.8667 | 0.6609 | 0.7667 | 0.7024 | 0.6759 | 0.6000 | 1.8 |
| 3. Original C8 Baseline (Hybrid RRF k=5) | CPU | 0.7833 | 0.8833 | 0.8833 | 0.6730 | 0.8278 | 0.7471 | 0.7253 | 0.6667 | 9.1 |
| 4. + Contextual Chunking | CPU | 0.9167 | 0.9500 | 0.9500 | 0.7358 | 0.9333 | 0.8621 | 0.8209 | 0.9333 | 8.9 |
| 5. + Pre-filter & Recall-20 & Score-Aware | CPU | 0.9500 | 0.9667 | 0.9667 | 0.7654 | 0.9556 | 0.9024 | 0.8591 | 1.0000 | 14.9 |
| 6. + Cross-Encoder Rerank (Full Improved) | CPU | 0.9500 | 0.9667 | 0.9667 | 0.7638 | 0.9583 | 0.9139 | 0.8604 | 1.0000 | 2047.0 |
| **6. + Cross-Encoder Rerank (Full Improved)** | **RTX 5070 (GPU)** | **0.9500** | **0.9667** | **0.9667** | **0.7638** | **0.9583** | **0.9139** | **0.8604** | **1.0000** | **100.2** |

- **精度提升**：相比原始基线，`Hit@1` 提升 **+16.67pp**（`0.7833 → 0.9500`），`MRR@5` 提升 **+13.05pp**（`0.8278 → 0.9583`），`nDCG@5` 提升 **+13.51pp**（`0.7253 → 0.8604`），`FilterMatch@3` 达到 **100.0%**。
- **GPU 加速**：在 `NVIDIA GeForce RTX 5070`（`torch==2.11.0+cu128`）下，开启 Cross-Encoder 精排后的平均检索耗时由 CPU 的 `2047.0 ms` 降至 **`100.2 ms`**（提速约 **20.4 倍**）。

### 2. 分场景检索对比（Original Baseline vs Full Improved）

| 查询类别 | Baseline Hit@3 | Improved Hit@3 | Baseline MRR@5 | Improved MRR@5 | Baseline nDCG@5 | Improved nDCG@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `detail` | 1.0000 | 1.0000 | 0.9667 | 1.0000 | 0.9754 | 1.0000 |
| `ingredient_step` | 1.0000 | 1.0000 | 0.9556 | 0.9667 | 0.9667 | 0.9754 |
| `semantic_recommend` | 0.8667 | 0.8667 | 0.7889 | 0.8667 | 0.5797 | 0.6361 |
| `metadata_filter` | 0.6667 | 1.0000 | 0.6000 | 1.0000 | 0.3794 | 0.8301 |

### 3. 端到端生成质量评测（16 条分层抽样，DeepSeek LLM-as-a-Judge，CPU 检索）

| 系统版本 | Faithfulness (1-5) | Relevancy (1-5) | Completeness (1-5) | Avg Score | 有效上下文率 | Avg E2E Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Original C8 Baseline | 4.25 | 4.19 | 3.50 | 3.98 | 81.2% | 3.48 |
| **Full Improved System** | **5.00** | **4.50** | **3.69** | **4.40** | **100.0%** | **5.10** |

---

## 三、项目结构

```text
recipe-hybrid-rag/
├── config.py                     # 系统与消融配置（含 DEFAULT_CONFIG 与 RAGConfig.baseline()）
├── main.py                       # CLI 主程序入口（支持 --baseline 对照运行）
├── requirements.txt              # 核心依赖
├── .env.example                  # 环境变量配置模板
├── rag_modules/
│   ├── data_preparation.py       # Markdown 结构分块、上下文前缀注入与分数感知父文档聚合
│   ├── index_construction.py     # BGE Embedding + FAISS 持久化与指纹校验
│   ├── retrieval_optimization.py # 双路召回、BM25 清洗、前置过滤、RRF 与 Cross-Encoder 精排
│   └── generation_integration.py # 查询路由/重写、上下文截断保护与流式/非流式生成
├── evaluation/
│   ├── build_eval_dataset.py     # 构建 60 条程序化校验评测集
│   ├── eval_dataset.json         # 60 条评测查询集
│   ├── metrics.py                # Hit@K / Recall@K / MRR / nDCG / FilterMatch 指标实现
│   ├── run_ablation.py           # 6 组消融实验（支持 --only-full 单组快速复测）
│   ├── run_gen_eval.py           # 16 条端到端 LLM-as-a-Judge 生成评测
│   ├── ablation_results.json     # CPU 6 组消融明细
│   ├── full_gpu_result.json      # RTX 5070 GPU 全改进组明细
│   ├── gen_eval_results.json     # 端到端生成评测明细
│   └── EXPERIMENT_REPORT.md      # 汇总实验报告
└── data/cook/                    # 323 篇菜谱数据集（来自 HowToCook）
```

---

## 四、快速开始

```bash
# 1. 安装依赖（Python 3.12 推荐，GPU 环境请安装对应 CUDA 版 PyTorch）
pip install -r requirements.txt

# 2. 配置 API Key（复制模板为 .env 并填入自己的密钥，切勿提交 .env）
cp .env.example .env

# 3. 启动交互式问答（默认启用优化增强模式）
python main.py

# 如需对比原始基线行为：
python main.py --baseline
```

### 复现评测实验

```bash
# 重新校验并生成 60 条评测数据集
python evaluation/build_eval_dataset.py

# 运行 6 组检索消融实验
python evaluation/run_ablation.py

# 仅运行 Full Improved 单组（例如测试 GPU 加速效果）
python evaluation/run_ablation.py --only-full

# 运行 16 条端到端生成评测（需配置 DEEPSEEK_API_KEY）
python evaluation/run_gen_eval.py
```

---

## 致谢

- 教程与基础框架参考：[datawhalechina/all-in-rag](https://github.com/datawhalechina/all-in-rag)（第八章）
- 食谱数据源：[Anduin2017/HowToCook](https://github.com/Anduin2017/HowToCook)

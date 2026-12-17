# 食谱 Hybrid RAG 系统优化与评测实验报告

- 评测数据集规模：`60` 条中文真实菜谱查询（`detail`、`ingredient_step`、`semantic_recommend`、`metadata_filter` 4 类各 15 条）
- 嵌入模型：`BAAI/bge-small-zh-v1.5` | 重排模型：`BAAI/bge-reranker-base`
- 对比硬件环境：CPU（`torch==2.15.0+cpu`）与 GPU（`NVIDIA GeForce RTX 5070`，`torch==2.11.0+cu128`）

## 一、检索阶段消融实验总表（CPU & GPU 合并对比，60 条查询，父文档粒度）

| 配置 | 运行设备 | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR@5 | nDCG@3 | nDCG@5 | FilterMatch@3 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Dense-Only (Baseline) | CPU | 0.7667 | 0.9167 | 0.9167 | 0.7133 | 0.8389 | 0.7946 | 0.7628 | 0.7778 | 5.6 |
| 2. BM25-Only (Baseline) | CPU | 0.6833 | 0.8667 | 0.8667 | 0.6609 | 0.7667 | 0.7024 | 0.6759 | 0.6000 | 1.8 |
| 3. Original C8 Baseline (Hybrid RRF k=5) | CPU | 0.7833 | 0.8833 | 0.8833 | 0.6730 | 0.8278 | 0.7471 | 0.7253 | 0.6667 | 9.1 |
| 4. + Contextual Chunking | CPU | 0.9167 | 0.9500 | 0.9500 | 0.7358 | 0.9333 | 0.8621 | 0.8209 | 0.9333 | 8.9 |
| 5. + Pre-filter & Recall-20 & Score-Aware | CPU | 0.9500 | 0.9667 | 0.9667 | 0.7654 | 0.9556 | 0.9024 | 0.8591 | 1.0000 | 14.9 |
| 6. + Cross-Encoder Rerank (Full Improved) | CPU | 0.9500 | 0.9667 | 0.9667 | 0.7638 | 0.9583 | 0.9139 | 0.8604 | 1.0000 | 2047.0 |
| **6. + Cross-Encoder Rerank (Full Improved)** | **RTX 5070 (GPU)** | **0.9500** | **0.9667** | **0.9667** | **0.7638** | **0.9583** | **0.9139** | **0.8604** | **1.0000** | **100.2** |

## 二、分场景指标对比（Original Baseline vs Full Improved）

| 查询类别 | Baseline Hit@3 | Improved Hit@3 | Baseline MRR@5 | Improved MRR@5 | Baseline nDCG@5 | Improved nDCG@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| detail | 1.0000 | 1.0000 | 0.9667 | 1.0000 | 0.9754 | 1.0000 |
| ingredient_step | 1.0000 | 1.0000 | 0.9556 | 0.9667 | 0.9667 | 0.9754 |
| semantic_recommend | 0.8667 | 0.8667 | 0.7889 | 0.8667 | 0.5797 | 0.6361 |
| metadata_filter | 0.6667 | 1.0000 | 0.6000 | 1.0000 | 0.3794 | 0.8301 |

## 三、端到端生成质量评测（16 条分层抽样，DeepSeek LLM-as-a-Judge，CPU 检索）

| 系统版本 | Faithfulness (1-5) | Relevancy (1-5) | Completeness (1-5) | Avg Score | 有效上下文率 | Avg E2E Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Original C8 Baseline | 4.25 | 4.19 | 3.50 | 3.98 | 81.2% | 3.48 |
| Full Improved System | 5.00 | 4.50 | 3.69 | 4.40 | 100.0% | 5.10 |

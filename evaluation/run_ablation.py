"""
第8章 RAG 系统检索消融实验脚本（6组配置 × 60条验证查询）
输出:
  - code/C8/evaluation/ablation_results.json
  - code/C8/evaluation/EXPERIMENT_REPORT.md
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

EVAL_DIR = Path(__file__).resolve().parent
C8_DIR = EVAL_DIR.parent
DATA_DIR = C8_DIR / "data" / "cook"
CACHE_DIR = EVAL_DIR / "cache"
sys.path.insert(0, str(C8_DIR))
sys.path.insert(0, str(EVAL_DIR))

from metrics import (
    capped_recall_at_k,
    filter_satisfaction_at_k,
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from rag_modules.data_preparation import DataPreparationModule
from rag_modules.index_construction import IndexConstructionModule
from rag_modules.retrieval_optimization import RetrievalOptimizationModule

BASELINE_CATEGORIES = ["荤菜", "素菜", "汤品", "甜品", "早餐", "主食", "水产", "调料", "饮品"]


@dataclass
class AblationConfig:
    name: str
    mode: str
    enable_contextual_chunking: bool
    recall_k: int
    use_metadata_prefilter: bool
    use_bm25_cleaning: bool
    enable_reranker: bool
    score_aware_parent: bool
    support_semi_finished_filter: bool


CONFIGS: List[AblationConfig] = [
    AblationConfig(
        name="1. Dense-Only (Baseline)",
        mode="dense",
        enable_contextual_chunking=False,
        recall_k=5,
        use_metadata_prefilter=False,
        use_bm25_cleaning=False,
        enable_reranker=False,
        score_aware_parent=False,
        support_semi_finished_filter=False,
    ),
    AblationConfig(
        name="2. BM25-Only (Baseline)",
        mode="bm25",
        enable_contextual_chunking=False,
        recall_k=5,
        use_metadata_prefilter=False,
        use_bm25_cleaning=False,
        enable_reranker=False,
        score_aware_parent=False,
        support_semi_finished_filter=False,
    ),
    AblationConfig(
        name="3. Original C8 Baseline (Hybrid RRF k=5)",
        mode="hybrid",
        enable_contextual_chunking=False,
        recall_k=5,
        use_metadata_prefilter=False,
        use_bm25_cleaning=False,
        enable_reranker=False,
        score_aware_parent=False,
        support_semi_finished_filter=False,
    ),
    AblationConfig(
        name="4. + Contextual Chunking",
        mode="hybrid",
        enable_contextual_chunking=True,
        recall_k=5,
        use_metadata_prefilter=False,
        use_bm25_cleaning=False,
        enable_reranker=False,
        score_aware_parent=False,
        support_semi_finished_filter=True,
    ),
    AblationConfig(
        name="5. + Pre-filter & Recall-20 & Score-Aware",
        mode="hybrid",
        enable_contextual_chunking=True,
        recall_k=20,
        use_metadata_prefilter=True,
        use_bm25_cleaning=True,
        enable_reranker=False,
        score_aware_parent=True,
        support_semi_finished_filter=True,
    ),
    AblationConfig(
        name="6. + Cross-Encoder Rerank (Full Improved)",
        mode="hybrid",
        enable_contextual_chunking=True,
        recall_k=20,
        use_metadata_prefilter=True,
        use_bm25_cleaning=True,
        enable_reranker=True,
        score_aware_parent=True,
        support_semi_finished_filter=True,
    ),
]


def extract_filters(query: str, support_semi_finished: bool) -> Dict[str, str]:
    filters: Dict[str, str] = {}
    categories = (
        DataPreparationModule.get_supported_categories()
        if support_semi_finished
        else BASELINE_CATEGORIES
    )
    for cat in categories:
        if cat in query:
            filters["category"] = cat
            break
    for diff in sorted(DataPreparationModule.get_supported_difficulties(), key=len, reverse=True):
        if diff in query:
            filters["difficulty"] = diff
            break
    return filters


def aggregate_metrics(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    n = len(rows)
    if n == 0:
        return {}
    keys = [
        "hit@1",
        "hit@3",
        "hit@5",
        "recall@3",
        "recall@5",
        "capped_recall@3",
        "capped_recall@5",
        "precision@3",
        "mrr@5",
        "ndcg@3",
        "ndcg@5",
        "latency_ms",
    ]
    summary = {k: sum(r[k] for r in rows) / n for k in keys}
    meta_rows = [r for r in rows if r["category"] == "metadata_filter"]
    if meta_rows:
        summary["filter_match@3"] = sum(r["filter_match@3"] for r in meta_rows) / len(meta_rows)
    return summary


def run_ablation(only_full: bool = False) -> Dict[str, Any]:
    with open(EVAL_DIR / "eval_dataset.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print("Loading shared embedding model (BAAI/bge-small-zh-v1.5)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )

    print("Loading shared Cross-Encoder reranker (BAAI/bge-reranker-base)...")
    reranker = CrossEncoder("BAAI/bge-reranker-base", device=device, max_length=512)

    if device == "cuda":
        # 轻量预热 CUDA kernel，避免首条查询计入冷启动编译耗时
        embeddings.embed_query("预热")
        reranker.predict([("预热", "预热")], batch_size=1, show_progress_bar=False)

    target_configs = [CONFIGS[-1]] if only_full else CONFIGS
    needed_ctx_flags = sorted({c.enable_contextual_chunking for c in target_configs})

    # 按需准备数据与缓存索引
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    envs: Dict[bool, Dict[str, Any]] = {}
    for ctx_flag in needed_ctx_flags:
        label = "ctx" if ctx_flag else "raw"
        idx_path = CACHE_DIR / f"index_{label}"
        dp = DataPreparationModule(str(DATA_DIR), enable_contextual_chunking=ctx_flag)
        dp.load_documents()
        chunks = dp.chunk_documents()

        idx_mod = IndexConstructionModule(
            model_name="BAAI/bge-small-zh-v1.5",
            index_save_path=str(idx_path),
            embeddings=embeddings,
            index_fingerprint={
                "embedding_model": "BAAI/bge-small-zh-v1.5",
                "enable_contextual_chunking": ctx_flag,
            },
        )
        vs = idx_mod.load_index()
        if vs is None:
            print(f"Building FAISS index for '{label}' ({len(chunks)} chunks)...")
            vs = idx_mod.build_vector_index(chunks)
            idx_mod.save_index()
        envs[ctx_flag] = {"dp": dp, "chunks": chunks, "vectorstore": vs}

    all_results: Dict[str, Any] = {"configs": [], "dataset_size": len(dataset), "device": device}

    for cfg in target_configs:
        print(f"\nRunning: {cfg.name}")
        env = envs[cfg.enable_contextual_chunking]
        dp: DataPreparationModule = env["dp"]
        retriever = RetrievalOptimizationModule(
            vectorstore=env["vectorstore"],
            chunks=env["chunks"],
            recall_k=cfg.recall_k,
            use_metadata_prefilter=cfg.use_metadata_prefilter,
            use_bm25_cleaning=cfg.use_bm25_cleaning,
            enable_reranker=cfg.enable_reranker,
            rerank_candidates=15,
            reranker=reranker if cfg.enable_reranker else None,
        )

        rows: List[Dict[str, Any]] = []
        for item in dataset:
            query = item["query"]
            gt = item["ground_truth_dishes"]
            exp_filters = item.get("expected_filters", {})
            active_filters = extract_filters(query, cfg.support_semi_finished_filter)

            t0 = time.perf_counter()
            if active_filters:
                if cfg.mode == "hybrid" and not cfg.use_metadata_prefilter:
                    chunks_out = retriever.metadata_filtered_search(query, active_filters, top_k=5)
                else:
                    chunks_out = retriever.search(query, top_k=5, filters=active_filters, mode=cfg.mode)
            else:
                chunks_out = retriever.search(query, top_k=5, filters=None, mode=cfg.mode)

            parent_docs = dp.get_parent_documents(chunks_out, score_aware=cfg.score_aware_parent)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            retrieved_names = [d.metadata["dish_name"] for d in parent_docs]

            row = {
                "id": item["id"],
                "category": item["category"],
                "query": query,
                "retrieved_dishes": retrieved_names[:5],
                "ground_truth_dishes": gt,
                "hit@1": hit_rate_at_k(retrieved_names, gt, 1),
                "hit@3": hit_rate_at_k(retrieved_names, gt, 3),
                "hit@5": hit_rate_at_k(retrieved_names, gt, 5),
                "recall@3": recall_at_k(retrieved_names, gt, 3),
                "recall@5": recall_at_k(retrieved_names, gt, 5),
                "capped_recall@3": capped_recall_at_k(retrieved_names, gt, 3),
                "capped_recall@5": capped_recall_at_k(retrieved_names, gt, 5),
                "precision@3": precision_at_k(retrieved_names, gt, 3),
                "mrr@5": mrr_at_k(retrieved_names, gt, 5),
                "ndcg@3": ndcg_at_k(retrieved_names, gt, 3),
                "ndcg@5": ndcg_at_k(retrieved_names, gt, 5),
                "filter_match@3": filter_satisfaction_at_k(parent_docs, exp_filters, 3),
                "latency_ms": latency_ms,
            }
            rows.append(row)

        overall = aggregate_metrics(rows)
        by_category = {
            cat: aggregate_metrics([r for r in rows if r["category"] == cat])
            for cat in ["detail", "ingredient_step", "semantic_recommend", "metadata_filter"]
        }
        print(
            f"  Hit@1={overall['hit@1']:.4f} | Hit@3={overall['hit@3']:.4f} | "
            f"Recall@5={overall['recall@5']:.4f} | MRR@5={overall['mrr@5']:.4f} | "
            f"nDCG@3={overall['ndcg@3']:.4f} | nDCG@5={overall['ndcg@5']:.4f} | "
            f"FilterMatch@3={overall.get('filter_match@3', 0):.4f} | "
            f"Avg Latency={overall['latency_ms']:.1f}ms"
        )
        all_results["configs"].append(
            {
                "name": cfg.name,
                "overall": overall,
                "by_category": by_category,
                "per_query": rows,
            }
        )

    if only_full:
        out_json = EVAL_DIR / "full_gpu_result.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"\nSaved single-config result to {out_json}")
        return all_results

    out_json = EVAL_DIR / "ablation_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    write_report(all_results)
    print(f"\nSaved ablation results to {out_json} and {EVAL_DIR / 'EXPERIMENT_REPORT.md'}")
    return all_results


def write_report(results: Dict[str, Any]):
    lines = [
        "# 第八章食谱 RAG 系统优化与评测实验报告",
        "",
        f"- 评测数据集规模：`{results['dataset_size']}` 条中文真实菜谱查询（`detail`、`ingredient_step`、`semantic_recommend`、`metadata_filter` 4 类各 15 条）",
        "- 嵌入模型：`BAAI/bge-small-zh-v1.5` | 重排模型：`BAAI/bge-reranker-base`（CPU）",
        "",
        "## 一、检索阶段消融实验总表（60 条查询，父文档粒度）",
        "",
        "| 配置 | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR@5 | nDCG@3 | nDCG@5 | FilterMatch@3 | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cfg in results["configs"]:
        o = cfg["overall"]
        lines.append(
            f"| {cfg['name']} | {o['hit@1']:.4f} | {o['hit@3']:.4f} | {o['hit@5']:.4f} | "
            f"{o['recall@5']:.4f} | {o['mrr@5']:.4f} | {o['ndcg@3']:.4f} | {o['ndcg@5']:.4f} | "
            f"{o.get('filter_match@3', 0.0):.4f} | {o['latency_ms']:.1f} |"
        )

    lines.extend(["", "## 二、分场景指标对比（Original Baseline vs Full Improved）", ""])
    base = results["configs"][2]
    imp = results["configs"][-1]
    lines.extend([
        "| 查询类别 | Baseline Hit@3 | Improved Hit@3 | Baseline MRR@5 | Improved MRR@5 | Baseline nDCG@5 | Improved nDCG@5 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cat in ["detail", "ingredient_step", "semantic_recommend", "metadata_filter"]:
        b = base["by_category"][cat]
        im = imp["by_category"][cat]
        lines.append(
            f"| {cat} | {b['hit@3']:.4f} | {im['hit@3']:.4f} | {b['mrr@5']:.4f} | {im['mrr@5']:.4f} | "
            f"{b['ndcg@5']:.4f} | {im['ndcg@5']:.4f} |"
        )

    with open(EVAL_DIR / "EXPERIMENT_REPORT.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="第8章 RAG 检索消融实验")
    parser.add_argument(
        "--only-full",
        action="store_true",
        help="仅运行 6. + Cross-Encoder Rerank (Full Improved)",
    )
    args = parser.parse_args()
    run_ablation(only_full=args.only_full)

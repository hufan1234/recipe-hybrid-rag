"""
信息检索与过滤满意度评测指标模块
"""

import math
from typing import Any, Dict, List, Sequence
from langchain_core.documents import Document


def hit_rate_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Top-K 命中率 (Hit@K): 前K个结果中是否至少包含1个相关文档"""
    if k <= 0 or not relevant:
        return 0.0
    rel_set = set(relevant)
    return 1.0 if any(doc_id in rel_set for doc_id in retrieved[:k]) else 0.0


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """标准召回率 (Recall@K): 前K个结果命中的相关文档数 / 总相关文档数"""
    if k <= 0 or not relevant:
        return 0.0
    rel_set = set(relevant)
    hits = sum(1 for doc_id in retrieved[:k] if doc_id in rel_set)
    return hits / len(rel_set)


def capped_recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """上界归一化召回率 (CappedRecall@K): 命中数 / min(k, 总相关文档数)"""
    if k <= 0 or not relevant:
        return 0.0
    rel_set = set(relevant)
    hits = sum(1 for doc_id in retrieved[:k] if doc_id in rel_set)
    denom = min(k, len(rel_set))
    return hits / denom if denom > 0 else 0.0


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """精确率 (Precision@K): 前K个结果中相关文档占比"""
    if k <= 0:
        return 0.0
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    rel_set = set(relevant)
    hits = sum(1 for doc_id in top_k if doc_id in rel_set)
    return hits / len(top_k)


def mrr_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """平均倒数排名 (MRR@K): 第一个相关文档排名的倒数"""
    if k <= 0 or not relevant:
        return 0.0
    rel_set = set(relevant)
    for idx, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in rel_set:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """归一化折损累计增益 (nDCG@K, 二元相关性)"""
    if k <= 0 or not relevant:
        return 0.0
    rel_set = set(relevant)
    dcg = 0.0
    for idx, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in rel_set:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(k, len(rel_set))
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def filter_satisfaction_at_k(
    retrieved_docs: Sequence[Document], expected_filters: Dict[str, Any], k: int
) -> float:
    """元数据过滤满意度 (FilterMatch@K): 返回结果中满足全部期望过滤条件的比例"""
    if not expected_filters:
        return 1.0
    top_k = list(retrieved_docs[:k])
    if not top_k:
        return 0.0

    matched = 0
    for doc in top_k:
        if all(doc.metadata.get(key) == val for key, val in expected_filters.items()):
            matched += 1
    return matched / len(top_k)

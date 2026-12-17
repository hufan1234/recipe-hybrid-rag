"""
检索优化模块
"""

import hashlib
import logging
import math
import re
from typing import Any, Dict, List, Optional

import jieba
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

_CHINESE_STOPWORDS = {
    "的", "了", "和", "是", "在", "与", "或", "将", "把", "个", "份", "约", "等",
    "可以", "需要", "每次", "制作", "确定", "计划", "如果", "以及", "进行", "如下",
    "参考", "建议", "注意", "一些", "一个", "这种", "那个", "怎么", "什么", "有哪些",
    "推荐", "请问", "一下", "比较", "非常", "然后", "接着", "最后", "备用", "适量",
    "少许", "材料", "原料", "工具", "步骤", "做法", "操作", "计算", "附加内容",
}
_TOKEN_VALID_RE = re.compile(r"^[A-Za-z0-9\u4e00-\u9fff]+$")


def _sigmoid(x: float) -> float:
    """数值稳定的Sigmoid转换"""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def _match_filters(metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
    """判断文档元数据是否满足过滤条件"""
    for key, value in filters.items():
        if key not in metadata:
            return False
        if isinstance(value, list):
            if metadata[key] not in value:
                return False
        else:
            if metadata[key] != value:
                return False
    return True


def _clone_doc(doc: Document) -> Document:
    """浅拷贝Document以避免跨查询污染共享metadata"""
    return Document(page_content=doc.page_content, metadata=dict(doc.metadata))


class RetrievalOptimizationModule:
    """检索优化模块 - 负责混合检索、元数据过滤与Cross-Encoder重排"""

    def __init__(
        self,
        vectorstore: FAISS,
        chunks: List[Document],
        recall_k: int = 20,
        use_metadata_prefilter: bool = True,
        use_bm25_cleaning: bool = True,
        enable_reranker: bool = True,
        rerank_model: str = "BAAI/bge-reranker-base",
        rerank_candidates: int = 15,
        reranker: Optional[Any] = None,
    ):
        """
        初始化检索优化模块

        Args:
            vectorstore: FAISS向量存储
            chunks: 文档块列表
            recall_k: 粗排各路检索召回数量
            use_metadata_prefilter: 是否启用元数据前置过滤
            use_bm25_cleaning: 是否对BM25分词进行停用词/标点清洗
            enable_reranker: 是否启用Cross-Encoder精排
            rerank_model: 重排模型名称或本地路径
            rerank_candidates: 送入精排的候选文档数
            reranker: 可选的预加载CrossEncoder实例（用于评测复用）
        """
        self.vectorstore = vectorstore
        self.chunks = chunks
        self.recall_k = recall_k
        self.use_metadata_prefilter = use_metadata_prefilter
        self.use_bm25_cleaning = use_bm25_cleaning
        self.enable_reranker = enable_reranker
        self.rerank_model = rerank_model
        self.rerank_candidates = rerank_candidates
        self.reranker = reranker
        self._filtered_bm25_cache: Dict[frozenset, Optional[BM25Retriever]] = {}
        self.setup_retrievers()

    def _tokenize(self, text: str) -> List[str]:
        """BM25分词函数（支持可选停用词与Markdown符号清洗）"""
        tokens = jieba.lcut(text)
        if not self.use_bm25_cleaning:
            return tokens
        cleaned = []
        for tok in tokens:
            t = tok.strip()
            if not t or t in _CHINESE_STOPWORDS:
                continue
            if _TOKEN_VALID_RE.match(t):
                cleaned.append(t.lower())
        return cleaned or tokens

    def setup_retrievers(self):
        """设置向量检索器、BM25检索器与Cross-Encoder重排器"""
        logger.info("正在设置检索器...")

        self.vector_retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.recall_k},
        )

        self.bm25_retriever = BM25Retriever.from_documents(
            self.chunks,
            k=self.recall_k,
            preprocess_func=self._tokenize,
        )

        if self.enable_reranker and self.reranker is None:
            import torch
            from sentence_transformers import CrossEncoder

            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"正在加载重排模型: {self.rerank_model} (device={device})")
            self.reranker = CrossEncoder(
                self.rerank_model,
                device=device,
                max_length=512,
            )
            logger.info("重排模型加载完成")

        logger.info("检索器设置完成")

    def _dense_search(
        self, query: str, recall_k: int, filters: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """执行向量检索（支持可选元数据前置过滤）"""
        if filters and self.use_metadata_prefilter:
            try:
                docs = self.vectorstore.similarity_search(
                    query,
                    k=recall_k,
                    filter=lambda meta: _match_filters(meta, filters),
                    fetch_k=len(self.chunks),
                )
                return [_clone_doc(d) for d in docs]
            except Exception:
                all_docs = self.vectorstore.similarity_search(query, k=len(self.chunks))
                filtered = [_clone_doc(d) for d in all_docs if _match_filters(d.metadata, filters)]
                return filtered[:recall_k]

        docs = self.vectorstore.similarity_search(query, k=recall_k)
        return [_clone_doc(d) for d in docs]

    def _get_filtered_bm25(self, filters: Dict[str, Any]) -> Optional[BM25Retriever]:
        """获取按元数据前置过滤后的BM25检索器（带缓存）"""
        cache_key = frozenset(
            (k, tuple(v) if isinstance(v, list) else v) for k, v in filters.items()
        )
        if cache_key not in self._filtered_bm25_cache:
            matched_chunks = [c for c in self.chunks if _match_filters(c.metadata, filters)]
            if not matched_chunks:
                self._filtered_bm25_cache[cache_key] = None
            else:
                self._filtered_bm25_cache[cache_key] = BM25Retriever.from_documents(
                    matched_chunks,
                    k=min(self.recall_k, len(matched_chunks)),
                    preprocess_func=self._tokenize,
                )
        return self._filtered_bm25_cache[cache_key]

    def _bm25_search(
        self, query: str, recall_k: int, filters: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """执行BM25检索（支持可选元数据前置过滤）"""
        if filters and self.use_metadata_prefilter:
            retriever = self._get_filtered_bm25(filters)
            if retriever is None:
                return []
            retriever.k = recall_k
            return [_clone_doc(d) for d in retriever.invoke(query)]

        self.bm25_retriever.k = recall_k
        return [_clone_doc(d) for d in self.bm25_retriever.invoke(query)]

    def _rerank_docs(self, query: str, docs: List[Document], top_k: int) -> List[Document]:
        """使用Cross-Encoder对候选文档进行精排"""
        if not docs or not self.enable_reranker or self.reranker is None:
            return docs[:top_k]

        candidates = docs[: max(top_k, self.rerank_candidates)]
        pairs = [(query, doc.page_content) for doc in candidates]
        logits = self.reranker.predict(pairs, batch_size=16, show_progress_bar=False)

        scored_docs: List[Document] = []
        for doc, logit in zip(candidates, logits):
            cloned = _clone_doc(doc)
            raw_logit = float(logit)
            cloned.metadata["rerank_logit"] = raw_logit
            cloned.metadata["rerank_score"] = _sigmoid(raw_logit)
            scored_docs.append(cloned)

        scored_docs.sort(key=lambda d: d.metadata["rerank_score"], reverse=True)
        return scored_docs[:top_k]

    def search(
        self,
        query: str,
        top_k: int = 3,
        filters: Optional[Dict[str, Any]] = None,
        mode: str = "hybrid",
    ) -> List[Document]:
        """
        统一检索入口（支持 dense / bm25 / hybrid，支持前置或后置过滤与精排）

        Args:
            query: 查询文本
            top_k: 返回结果数量
            filters: 可选元数据过滤条件
            mode: 检索模式 ("hybrid", "dense", "bm25")
        """
        if mode not in {"hybrid", "dense", "bm25"}:
            raise ValueError(f"不支持的检索模式: {mode}")

        active_filters = filters if (filters and self.use_metadata_prefilter) else None
        stage1_k = max(self.recall_k, top_k * 3)

        if mode == "dense":
            candidates = self._dense_search(query, stage1_k, filters=active_filters)
        elif mode == "bm25":
            candidates = self._bm25_search(query, stage1_k, filters=active_filters)
        else:
            vector_docs = self._dense_search(query, self.recall_k, filters=active_filters)
            bm25_docs = self._bm25_search(query, self.recall_k, filters=active_filters)
            candidates = self._rrf_rerank(vector_docs, bm25_docs)

        # 当关闭前置过滤但传入了 filters 时，保持原始基线的后置过滤行为
        if filters and not self.use_metadata_prefilter:
            candidates = [d for d in candidates if _match_filters(d.metadata, filters)]

        if self.enable_reranker and self.reranker is not None:
            return self._rerank_docs(query, candidates, top_k=top_k)
        return candidates[:top_k]

    def hybrid_search(self, query: str, top_k: int = 3) -> List[Document]:
        """
        混合检索 - 结合向量检索和BM25检索，使用RRF重排（可选Cross-Encoder精排）
        """
        return self.search(query, top_k=top_k, filters=None, mode="hybrid")

    def metadata_filtered_search(
        self, query: str, filters: Dict[str, Any], top_k: int = 5
    ) -> List[Document]:
        """
        带元数据过滤的检索
        """
        if not self.use_metadata_prefilter:
            # 忠实复现基线后置过滤逻辑：先做 top_k*3 的 RRF 融合，再过滤
            docs = self.search(query, top_k=top_k * 3, filters=None, mode="hybrid")
            filtered_docs = [d for d in docs if _match_filters(d.metadata, filters)]
            return filtered_docs[:top_k]

        return self.search(query, top_k=top_k, filters=filters, mode="hybrid")

    def _rrf_rerank(
        self, vector_docs: List[Document], bm25_docs: List[Document], k: int = 60
    ) -> List[Document]:
        """
        使用RRF (Reciprocal Rank Fusion) 算法重排文档
        """
        doc_scores: Dict[str, float] = {}
        doc_objects: Dict[str, Document] = {}

        for rank, doc in enumerate(vector_docs):
            doc_id = hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()
            doc_objects[doc_id] = doc
            rrf_score = 1.0 / (k + rank + 1)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0.0) + rrf_score

        for rank, doc in enumerate(bm25_docs):
            doc_id = hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()
            doc_objects[doc_id] = doc
            rrf_score = 1.0 / (k + rank + 1)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0.0) + rrf_score

        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        reranked_docs = []
        for doc_id, final_score in sorted_docs:
            doc = _clone_doc(doc_objects[doc_id])
            doc.metadata["rrf_score"] = final_score
            reranked_docs.append(doc)

        logger.info(
            f"RRF重排完成: 向量检索{len(vector_docs)}个文档, BM25检索{len(bm25_docs)}个文档, 合并后{len(reranked_docs)}个文档"
        )
        return reranked_docs

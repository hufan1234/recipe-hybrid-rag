"""
RAG系统配置文件
"""

from dataclasses import asdict, dataclass
from typing import Dict, Any

@dataclass
class RAGConfig:
    """RAG系统配置类"""

    # 路径配置
    data_path: str = "./data/cook"
    index_save_path: str = "./vector_index"

    # 模型配置
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    llm_model: str = "glm-4.7-flash-free"

    # 检索配置
    top_k: int = 3
    enable_contextual_chunking: bool = True
    recall_k: int = 20
    use_metadata_prefilter: bool = True
    use_bm25_cleaning: bool = True
    enable_reranker: bool = True
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_candidates: int = 15
    use_score_aware_parent_ranking: bool = True

    # 生成配置
    temperature: float = 0.1
    max_tokens: int = 2048
    context_max_length: int = 4000
    allow_context_truncation: bool = True

    @classmethod
    def baseline(cls) -> 'RAGConfig':
        """返回原始第8章基线配置（用于A/B对比与消融实验）"""
        return cls(
            enable_contextual_chunking=False,
            recall_k=5,
            use_metadata_prefilter=False,
            use_bm25_cleaning=False,
            enable_reranker=False,
            use_score_aware_parent_ranking=False,
            context_max_length=2000,
            allow_context_truncation=False,
        )

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'RAGConfig':
        """从字典创建配置对象"""
        return cls(**config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)

# 默认配置实例
DEFAULT_CONFIG = RAGConfig()

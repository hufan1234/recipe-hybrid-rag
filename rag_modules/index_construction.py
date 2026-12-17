"""
索引构建模块
"""

import json
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import torch

logger = logging.getLogger(__name__)

class IndexConstructionModule:
    """索引构建模块 - 负责向量化和索引构建"""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        index_save_path: str = "./vector_index",
        embeddings: Optional[HuggingFaceEmbeddings] = None,
        index_fingerprint: Optional[Dict[str, Any]] = None,
    ):
        """
        初始化索引构建模块

        Args:
            model_name: 嵌入模型名称
            index_save_path: 索引保存路径
            embeddings: 可选的预加载嵌入模型实例（用于评测复用）
            index_fingerprint: 可选的索引指纹元数据（用于校验缓存索引是否需要重建）
        """
        self.model_name = model_name
        self.index_save_path = index_save_path
        self.embeddings = embeddings
        self.index_fingerprint = index_fingerprint
        self.vectorstore = None
        if self.embeddings is None:
            self.setup_embeddings()
    
    def setup_embeddings(self):
        """初始化嵌入模型"""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"正在初始化嵌入模型: {self.model_name} (device={device})")
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={'device': device},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        logger.info("嵌入模型初始化完成")
    
    def build_vector_index(self, chunks: List[Document]) -> FAISS:
        """
        构建向量索引
        
        Args:
            chunks: 文档块列表
            
        Returns:
            FAISS向量存储对象
        """
        logger.info("正在构建FAISS向量索引...")
        
        if not chunks:
            raise ValueError("文档块列表不能为空")
        
        # 构建FAISS向量存储
        self.vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=self.embeddings
        )
        
        logger.info(f"向量索引构建完成，包含 {len(chunks)} 个向量")
        return self.vectorstore
    
    def add_documents(self, new_chunks: List[Document]):
        """
        向现有索引添加新文档
        
        Args:
            new_chunks: 新的文档块列表
        """
        if not self.vectorstore:
            raise ValueError("请先构建向量索引")
        
        logger.info(f"正在添加 {len(new_chunks)} 个新文档到索引...")
        self.vectorstore.add_documents(new_chunks)
        logger.info("新文档添加完成")

    def save_index(self):
        """
        保存向量索引到配置的路径
        """
        if not self.vectorstore:
            raise ValueError("请先构建向量索引")

        # 确保保存目录存在
        Path(self.index_save_path).mkdir(parents=True, exist_ok=True)

        self.vectorstore.save_local(self.index_save_path)
        if self.index_fingerprint is not None:
            meta_path = Path(self.index_save_path) / "index_meta.json"
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(self.index_fingerprint, f, ensure_ascii=False, indent=2)
        logger.info(f"向量索引已保存到: {self.index_save_path}")
    
    def load_index(self):
        """
        从配置的路径加载向量索引

        Returns:
            加载的向量存储对象，如果加载失败或指纹不匹配返回None
        """
        if not self.embeddings:
            self.setup_embeddings()

        index_dir = Path(self.index_save_path)
        if not index_dir.exists():
            logger.info(f"索引路径不存在: {self.index_save_path}，将构建新索引")
            return None

        if self.index_fingerprint is not None:
            meta_path = index_dir / "index_meta.json"
            if not meta_path.exists():
                logger.info("索引缺少指纹文件 index_meta.json，将重建索引以匹配当前分块配置")
                return None
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    saved_meta = json.load(f)
                if saved_meta != self.index_fingerprint:
                    logger.info(
                        f"索引指纹不匹配 (缓存={saved_meta}, 当前={self.index_fingerprint})，将重建索引"
                    )
                    return None
            except Exception as e:
                logger.warning(f"读取索引指纹失败: {e}，将重建索引")
                return None

        try:
            self.vectorstore = FAISS.load_local(
                self.index_save_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            logger.info(f"向量索引已从 {self.index_save_path} 加载")
            return self.vectorstore
        except Exception as e:
            logger.warning(f"加载向量索引失败: {e}，将构建新索引")
            return None
    
    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        """
        相似度搜索
        
        Args:
            query: 查询文本
            k: 返回结果数量
            
        Returns:
            相似文档列表
        """
        if not self.vectorstore:
            raise ValueError("请先构建或加载向量索引")
        
        return self.vectorstore.similarity_search(query, k=k)

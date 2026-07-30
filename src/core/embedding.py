"""嵌入模型单例模块

避免多处各自加载同一份模型到内存。
"""
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

_embedding_instance = None


def get_embedding():
    """懒加载单例：首次调用时加载模型，后续返回缓存实例。"""
    global _embedding_instance
    if _embedding_instance is None:
        _embedding_instance = HuggingFaceEmbeddings(
            model_name=os.getenv("MODEL_NAME"),
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embedding_instance

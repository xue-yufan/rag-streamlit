"""知识库服务模块

提供基于 MD5 的文件去重与知识库写入能力。
"""
import os
import json
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.core.embedding import get_embedding
from src.utils.md5 import check_md5, save_md5, get_string_md5
from datetime import datetime


load_dotenv()
my_collection_name = os.getenv("MY_COLLECTION_NAME")
my_chroma_db = os.getenv("MY_CHROMA_DB")
chunk_size = int(os.getenv("CHUNK_SIZE"))
chunk_overlap = int(os.getenv("CHUNK_OVERLAP"))
separators = json.loads(os.getenv("SEPARATORS"))
max_split_char_number = int(os.getenv("MAX_SPLIT_CHAR_NUMBER"))


class KnowledgeBaseService(object):
    def __init__(self):
        os.makedirs(my_chroma_db, exist_ok=True)

        self.chroma = Chroma(
            collection_name=my_collection_name,
            embedding_function=get_embedding(),
            persist_directory=my_chroma_db,
        )
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=len,
        )

    def upload_by_str(self, data: str, file_name: str) -> str:
        """将字符串数据上传至知识库。

        Returns:
            "[成功]..."  上传成功
            "[跳过]..."  内容重复，已跳过
        """
        md5_hex = get_string_md5(data)

        if check_md5(md5_hex):
            return "[跳过]文件已存在向量数据库"

        if len(data) > max_split_char_number:
            knowledge_chunks: list[str] = self.spliter.split_text(data)
        else:
            knowledge_chunks: list[str] = [data]

        metadata = {
            "source": file_name,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operator": "wenyuan",
        }

        self.chroma.add_texts(
            texts=knowledge_chunks,
            metadatas=[metadata for _ in knowledge_chunks],
        )

        save_md5(md5_hex)

        return "[成功]内容已经成功载入向量数据库"

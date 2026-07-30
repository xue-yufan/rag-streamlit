import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from src.core.embedding import get_embedding

load_dotenv()

class VectorStoreService(object):
    def __init__(self):
        my_collection_name = os.getenv("MY_COLLECTION_NAME")
        my_chroma_db = os.getenv("MY_CHROMA_DB")

        os.makedirs(my_chroma_db, exist_ok=True)

        self.vector_store = Chroma(
            collection_name=my_collection_name,
            embedding_function=get_embedding(),
            persist_directory=my_chroma_db,
        )

    def get_retriever(self):
        top_k = int(os.getenv("TOP_K", "4"))
        return self.vector_store.as_retriever(search_kwargs={"k": top_k})

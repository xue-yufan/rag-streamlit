import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_deepseek import ChatDeepSeek
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from src.core.vector_store import VectorStoreService
from src.utils.file_history_store import get_history

load_dotenv()
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")

def _format_docs(docs: list) -> str:
    if not docs:
        return "无相关参考资料"
    return "".join(
        f"文档片段：{doc.page_content}\n文档元数据：{doc.metadata}\n\n"
        for doc in docs
    )

class RAGService:
    def __init__(self):
        self.vector_store = VectorStoreService()
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", "以提供的已知参考资料为主，简洁和专业的回答用户问题。参考资料：{context}"),
            ("system", "并且我提供用户的对话历史记录如下。"),
            MessagesPlaceholder("history"),
            ("user", "用户提问：{input}")
        ])
        self.chat_model = ChatDeepSeek(
            model="deepseek-chat",
            api_key=deepseek_api_key,
            temperature=0.3,
            max_tokens=200,
        )
        self.chain = self._build_chain()

    def _build_chain(self):
        """
        构建 RAG 链，并包装为支持多轮对话历史的可运行对象。

        链结构（数据流向）：
            输入字典（包含 "input" 和由历史管理注入的 "history"）
            ↓
            RunnableLambda(enrich_input)    # 检索文档，添加 "context"
            ↓
            ChatPromptTemplate              # 填充模板，生成消息列表
            ↓
            ChatDeepSeek                    # 调用大模型
            ↓
            StrOutputParser                 # 提取文本答案
            ↓
            返回字符串

        返回:
            RunnableWithMessageHistory: 带历史管理功能的链。
        """

        # 获取检索器，用于从向量库中查找相关文档
        retriever = self.vector_store.get_retriever()

        # ---------- 步骤1：定义输入扩充函数 ----------
        def enrich_input(inputs: dict) -> dict:
            """
            由 RunnableLambda 调用的内部函数。
            作用：在保留原始输入字段（"input" 和 "history"）的同时，新增 "context" 字段。

            参数:
                inputs (dict): 包含用户问题 ("input") 和历史消息 ("history") 的字典。

            返回:
                dict: 扩充后的字典，新增 "context" 键，值为检索并格式化后的上下文字符串。
            """
            # 根据用户问题检索相关文档
            docs = retriever.invoke(inputs["input"])
            # 格式化文档为上下文字符串
            inputs["context"] = _format_docs(docs)  # _format_docs 为外部辅助函数
            return inputs

        # 将函数包装为 RunnableLambda，使其成为链的一环
        enrich_step = RunnableLambda(enrich_input)

        # ---------- 步骤2：构建基础链（无历史记忆） ----------
        # 基础链按顺序执行：扩充输入 → 填充模板 → 模型推理 → 解析输出
        base_chain = (
            enrich_step                         # 输入: {"input": "...", "history": [...]} → 增加 "context"
            | self.prompt_template              # 使用 "input"、"history"、"context" 填充模板，生成提示词
            | self.chat_model                   # 调用 DeepSeek 模型生成回答
            | StrOutputParser()                 # 从模型输出中提取字符串
        )

        # ---------- 步骤3：包装为带历史记录的链 ----------
        # RunnableWithMessageHistory 负责：
        #   1. 根据 session_id 从 get_history 工厂获取/创建历史存储对象。
        #   2. 在调用 base_chain 之前，将历史消息列表注入到输入字典的 "history" 键。
        #   3. 调用 base_chain 之后，将本次对话（输入+输出）保存到历史存储中。
        conversation_chain = RunnableWithMessageHistory(
            base_chain,
            get_history,                       # 工厂函数: session_id → BaseChatMessageHistory
            input_messages_key="input",        # 指明用户输入字段名（对应模板中的 {input}）
            history_messages_key="history",    # 指明历史消息字段名（对应 MessagesPlaceholder("history")）
        )
        return conversation_chain

if __name__ == "__main__":
    session_config = {"configurable": {"session_id": "user_01"}}
    rag = RAGService()
    res = rag.chain.invoke(
        {"input": "我体重180斤，尺码推荐"},
        config=session_config
    )
    print(res)
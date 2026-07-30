from typing import Sequence
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict
import os, json




def get_history(session_id):
    return FileChatMessageHistory(session_id, "./chat_history")

class FileChatMessageHistory(BaseChatMessageHistory):
    def __init__(self, session_id, storage_path):
        """
        初始化FileChatMessageHistory对象
        :param session_id: 会话ID
        :param storage_path: 存储路径
        """
        self.session_id = session_id
        self.storage_path = storage_path
        """ 完整的文件路径 """
        self.file_path = os.path.join(self.storage_path, self.session_id)

        """ 确保文件路径存在 """
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)


    def add_messages(self, messages: Sequence[BaseMessage]):
        """ Squence序列：类似于list, tuple """
        all_messages = list(self.messages)
        all_messages.extend(messages)

        """ 
        数据同步到本地文件中：
        将BaseMessage对象序列化成JSON格式，并保存到文件中
        message_to_dict: BaseMessages实例 -> dict(采用列表推导式完成)

            源码：（BaseMessages实例 -> dict）
            |   new_messages = []
            |   for message in all_messages:
            |       dic = message_to_dict(message)
            |       new_messages.append(dic)
            |
            改为列表推导式：（BaseMessages实例 -> dict）
            |   new_messages = [message_to_dict(message) for message in all_messages]

        """
        new_messages = [message_to_dict(messages) for messages in all_messages]

        """ 写入文件 """
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump(new_messages, f)


    @property
    def messages(self) -> list[BaseMessage]:
        """ 
        @property修饰符将属性方法变为属性 
        messages: list[dict] -> list[BaseMessage]
        """
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                message_data = json.load(f)
                return messages_from_dict(message_data)
        except FileNotFoundError:
            return []


    def clear(self) -> None:
        """
        清空会话
        """
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump([], f)

"""MD5 工具模块

提供文件去重所需的 MD5 计算、缓存查询、持久化能力。
"""
import os
import hashlib
from dotenv import load_dotenv

load_dotenv()

md5_path = os.getenv("MD5_PATH")

# ── MD5 内存缓存：启动时加载已有记录，后续 O(1) 查询 ──
_known_md5: set[str] = set()


def _init_md5_cache():
    """从 md5 文件初始化内存缓存。"""
    if os.path.exists(md5_path):
        with open(md5_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    _known_md5.add(stripped)


_init_md5_cache()


def check_md5(md5_str: str) -> bool:
    """检查 MD5 是否已存在。"""
    return md5_str in _known_md5


def save_md5(md5_str: str) -> None:
    """持久化 MD5 并同步更新内存缓存。"""
    _known_md5.add(md5_str)
    os.makedirs(os.path.dirname(md5_path), exist_ok=True)
    with open(md5_path, "a", encoding="utf-8") as f:
        f.write(md5_str + "\n")


def get_string_md5(input_str: str, encoding: str = "utf-8") -> str:
    """计算字符串的 32 位小写 MD5 哈希值。"""
    str_bytes = input_str.encode(encoding=encoding)
    md5_obj = hashlib.md5()
    md5_obj.update(str_bytes)
    return md5_obj.hexdigest()

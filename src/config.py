"""配置：路径、模型名、检索参数。都是教程里出现过的概念。"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env", override=False)  # 对应教程的 load_dotenv()

KB_DIR = ROOT / "kb"
STORE_PATH = ROOT / "data" / "vectorstore.pkl"
STORE_PATH.parent.mkdir(exist_ok=True)

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")

EMBED_MODEL = "text-embedding-v4"   # 教程 05 课用的模型
LLM_MODEL = "deepseek-chat"          # 对话模型

SCORE_THRESHOLD = 0.45   # 判定"知识库有没有相关内容"的阈值
TOP_K = 4                # 检索返回几条


def require_keys() -> None:
    missing = [k for k in ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY") if not os.getenv(k)]
    if missing:
        raise RuntimeError(f"缺少环境变量：{', '.join(missing)}，请复制 .env.example 为 .env")

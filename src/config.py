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

SCORE_THRESHOLD = 0.45   # 判定"知识库有没有相关内容"的阈值（看稠密相似度）
TOP_K = 4                # 检索返回几条

# 混合检索参数（教程 08/09 课）
RANKER_TYPE = "rrf"      # 融合策略："rrf" 或 "weighted"，对应教程的 ranker_type
RRF_K = 60               # RRF 常数，教程 09 课 ranker_params={"k": 60} 的默认值
DENSE_WEIGHT = 0.6       # 加权融合时稠密那一路的权重
SPARSE_WEIGHT = 0.4      # 加权融合时 BM25 那一路的权重


def require_keys() -> None:
    missing = [k for k in ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY") if not os.getenv(k)]
    if missing:
        raise RuntimeError(f"缺少环境变量：{', '.join(missing)}，请复制 .env.example 为 .env")

"""检索：用教程 06 课的 similarity_search_with_score 取相似文档。

对应教程：
    06 课  vectorstore.similarity_search_with_score(query, k)
返回的是 list[tuple[Document, float]]，分数越高越相关。
"""
from __future__ import annotations

from langchain_core.documents import Document

from .config import SCORE_THRESHOLD, TOP_K
from .ingest import load_store


def retrieve(query: str, k: int = TOP_K) -> list[tuple[Document, float]]:
    """按语义相似度检索，返回 (文档, 相似度) 列表。"""
    store = load_store()
    return store.similarity_search_with_score(query, k=k)


def is_relevant(results: list[tuple[Document, float]]) -> bool:
    """最高分是否过阈值——用于拒答判定。"""
    return bool(results) and results[0][1] >= SCORE_THRESHOLD


def format_context(results: list[tuple[Document, float]]) -> tuple[str, list[dict]]:
    """把检索结果拼成给大模型看的资料，并生成引用来源。"""
    parts = []
    sources = []
    for i, (doc, score) in enumerate(results, 1):
        source = doc.metadata.get("source", "未知来源")
        section = doc.metadata.get("H2", doc.metadata.get("H1", ""))
        parts.append(f"[{i}] 来源：{source} · {section}\n{doc.page_content}")
        sources.append({"index": str(i), "source": source, "section": section, "score": f"{score:.3f}"})
    return "\n\n".join(parts), sources


if __name__ == "__main__":
    for q in ["牙龈出血要紧吗", "拔牙后多久能吃饭", "今天天气怎么样"]:
        results = retrieve(q)
        print(f"\n问题：{q} | 相关：{is_relevant(results)}")
        for doc, score in results[:3]:
            print(f"  [{score:.3f}] {doc.metadata.get('source')} / {doc.metadata.get('H2')}")

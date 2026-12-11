"""混合检索：稠密向量（dense）+ BM25 稀疏向量（sparse）两路召回，再融合排序。

对应教程第 4 章 08/09 课：
    08 课  dense_search / sparse_search 两路检索，WeightedRanker / RRFRanker 融合
    09 课  vectorstore.similarity_search_with_score(
               query, ranker_type="rrf"/"weighted", ranker_params={...})

教程用 Milvus 的 BM25BuiltInFunction 建稀疏向量；这里没有 Milvus，
稠密那一路用 InMemoryVectorStore，稀疏那一路用纯 Python 的 BM25Index，
再用 RRF / 加权融合——写法和概念与教程一致。

融合为什么用 RRF 而不是直接把两路分数相加（面试常问）：
    dense 的余弦相似度在 0~1，BM25 分数没有上界，两者量纲不同，直接相加会被
    BM25 主导。RRF 不看分数本身、只看名次：score = Σ 1/(k + rank)，
    各路地位平等，工程上更稳健。教程 09 课默认就是 ranker_type="rrf"、k=60。
"""
from __future__ import annotations

from functools import lru_cache

from langchain_core.documents import Document

from .bm25 import BM25Index
from .config import (
    DENSE_WEIGHT,
    RANKER_TYPE,
    RRF_K,
    SCORE_THRESHOLD,
    SPARSE_WEIGHT,
    TOP_K,
)
from .ingest import load_store


def _doc_key(doc: Document) -> tuple:
    """文档唯一键：source + chunk_id（检索返回的是副本，不能用对象身份比对）。"""
    return (doc.metadata.get("source", ""), doc.metadata.get("chunk_id", -1))


@lru_cache(maxsize=1)
def _get_bm25() -> tuple[BM25Index, list[Document]]:
    """构建 BM25 索引（只建一次，缓存复用）。返回索引和对应的文档列表。"""
    store = load_store()
    docs = [Document(page_content=v["text"], metadata=v["metadata"])
            for v in store.store.values()]
    return BM25Index([d.page_content for d in docs]), docs


def hybrid_search(
    query: str,
    k: int = TOP_K,
    ranker_type: str = RANKER_TYPE,
    ranker_params: dict | None = None,
) -> list[tuple[Document, float]]:
    """稠密 + 稀疏两路检索并融合。返回 (文档, 稠密相似度)，兼容原 retrieve 接口。

    ranker_type:
        "rrf"      —— 按名次融合，score = Σ 1/(k + rank)，k 默认 60（教程默认）
        "weighted" —— 名次倒数加权相加，权重见 ranker_params={"weights": [dense, sparse]}
    """
    store = load_store()
    ranker_params = ranker_params or {}

    # ---- 第一路：稠密向量语义检索（教程 06 课）----
    # 多取一些候选，融合后才有得选
    candidate_n = min(len(store.store), k * 3)
    dense_raw = store.similarity_search_with_score(query, k=candidate_n)
    dense_scores: dict[tuple, float] = {_doc_key(d): float(s) for d, s in dense_raw}
    dense_rank = {key: r for r, key in enumerate(dense_scores, start=1)}

    # ---- 第二路：BM25 关键词检索（教程 08 课的 sparse）----
    bm25_index, docs = _get_bm25()
    bm25_hits = bm25_index.top_k(query, candidate_n)
    # BM25Hit.index 是 docs 的下标；映射到文档唯一键
    bm25_by_key: dict[tuple, float] = {}
    for hit in bm25_hits:
        bm25_by_key[_doc_key(docs[hit.index])] = hit.score
    bm25_rank = {key: r for r, key in enumerate(bm25_by_key, start=1)}

    # ---- 融合两路（教程 08/09 课）----
    all_keys = set(dense_scores) | set(bm25_by_key)
    key_to_doc = {_doc_key(d): d for d, _ in dense_raw}
    if ranker_type == "weighted":
        w = ranker_params.get("weights", [DENSE_WEIGHT, SPARSE_WEIGHT])
    else:  # rrf（默认）
        rrf_k = ranker_params.get("k", RRF_K)

    fused: dict[tuple, float] = {}
    for key in all_keys:
        if key not in key_to_doc:
            # BM25 命中但 dense 前 N 没返回的，从缓存文档里找
            for d in docs:
                if _doc_key(d) == key:
                    key_to_doc[key] = d
                    break
        if ranker_type == "weighted":
            d_norm = 1.0 / (RRF_K + dense_rank[key]) if key in dense_rank else 0.0
            s_norm = 1.0 / (RRF_K + bm25_rank[key]) if key in bm25_rank else 0.0
            fused[key] = w[0] * d_norm + w[1] * s_norm
        else:
            score = 0.0
            if key in dense_rank:
                score += 1.0 / (rrf_k + dense_rank[key])
            if key in bm25_rank:
                score += 1.0 / (rrf_k + bm25_rank[key])
            fused[key] = score

    ranked = sorted(fused, key=lambda key: -fused[key])[:k]
    # 第二个字段仍返回稠密相似度：下游用它判阈值、前端展示"相似度"，语义不变
    return [(key_to_doc[key], dense_scores.get(key, 0.0)) for key in ranked]


def retrieve(query: str, k: int = TOP_K) -> list[tuple[Document, float]]:
    """默认入口：混合检索。保持原签名，agent/chat/接口都无需改动。"""
    return hybrid_search(query, k=k, ranker_type=RANKER_TYPE)


def is_relevant(results: list[tuple[Document, float]]) -> bool:
    """最高稠密相似度是否过阈值——用于拒答判定。"""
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
        print(f"\n问题：{q} | 相关：{is_relevant(retrieve(q))}")
        for doc, score in retrieve(q)[:3]:
            print(f"  [{score:.3f}] {doc.metadata.get('source')} / {doc.metadata.get('H2')}")

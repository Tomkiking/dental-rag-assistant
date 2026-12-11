"""BM25 稀疏检索：对应教程第 4 章 08/09 课的「稀疏向量」那一路。

教程里用 Milvus 的 BM25BuiltInFunction 自动把文档转成稀疏向量
（analyzer_params={"type": "chinese"} 指定中文分词）。这里没有 Milvus，
所以用纯 Python 实现同样的 BM25 逻辑，写法和概念与教程保持一致：
    - 建库时统计词频，检索时给每个文档打一个关键词相关分
    - 中文按连续汉字串切成 bigram（二字词），相当于一个轻量中文分词

为什么需要这一路（面试可讲）：
    dense 向量擅长语义相似，但专有名词、药名、数字容易漏；
    BM25 擅长精确词项命中，但对同义表述无能为力。两路互补。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

# 中文按连续汉字串整体匹配，再切 bigram；英文/数字按词切分
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """轻量中文分词：连续汉字切二字词，英文数字按词。"""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        token = match.group()
        if "\u4e00" <= token[0] <= "\u9fff":
            for i in range(len(token) - 1):
                tokens.append(token[i : i + 2])
            if len(token) == 1:
                tokens.append(token)
        else:
            tokens.append(token.lower())
    return tokens


@dataclass
class BM25Hit:
    """一条 BM25 命中结果。index 对应候选文档的序号，score 是关键词分。"""
    index: int
    score: float


class BM25Index:
    """在一批文档文本上构建 BM25 索引，给查询打分。

    对应教程里 Milvus 自动做的「建库时生成稀疏向量」这一步，
    这里手动实现，方便看清 BM25 的原理。
    """

    def __init__(self, texts: list[str]):
        self.n_docs = len(texts)
        self.doc_tokens = [tokenize(t) for t in texts]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avg_len = (sum(self.doc_len) / self.n_docs) if self.n_docs else 1.0
        self.k1, self.b = 1.5, 0.75

        # 逆文档频率要用到「多少个文档含这个词」
        self.df: dict[str, int] = {}
        for toks in self.doc_tokens:
            for t in set(toks):
                self.df[t] = self.df.get(t, 0) + 1

    def scores(self, query: str) -> list[float]:
        """返回每个文档对查询的 BM25 分数，顺序与建库时的 texts 一致。"""
        q_tokens = tokenize(query)
        scores = [0.0] * self.n_docs
        for token in q_tokens:
            df = self.df.get(token, 0)
            if df == 0:
                continue
            idf = math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))
            for i, toks in enumerate(self.doc_tokens):
                tf = toks.count(token)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
                scores[i] += idf * (tf * (self.k1 + 1)) / denom
        return scores

    def top_k(self, query: str, k: int) -> list[BM25Hit]:
        """返回 BM25 分数最高的 k 条（分数为 0 的不算命中）。"""
        scores = self.scores(query)
        ranked = sorted(
            (BM25Hit(i, s) for i, s in enumerate(scores) if s > 0),
            key=lambda h: -h.score,
        )
        return ranked[:k]


if __name__ == "__main__":
    texts = [
        "牙龈出血可能是牙周病，需要注意口腔卫生",
        "种植牙的价格大概在几千到上万元",
        "今天天气怎么样",
    ]
    index = BM25Index(texts)
    for q in ["牙龈出血", "种植牙价格"]:
        print(f"\n查询：{q}")
        for hit in index.top_k(q, 2):
            print(f"  [{hit.score:.3f}] {texts[hit.index]}")

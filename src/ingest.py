"""建索引：文档切分 → 向量化 → 存入 VectorStore。

这段代码对应教程第4章的 04、05、06 三课：
    04 课  MarkdownHeaderTextSplitter  按标题切分
    05 课  DashScopeEmbeddings         文字变向量
    06 课  InMemoryVectorStore         存进向量库
"""
from __future__ import annotations

import pickle

from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import MarkdownHeaderTextSplitter

from .config import DASHSCOPE_API_KEY, EMBED_MODEL, KB_DIR, STORE_PATH

# 教程 04 课：按几级标题切
HEADERS_TO_SPLIT_ON = [("#", "H1"), ("##", "H2"), ("###", "H3")]


def split_all_docs() -> list:
    """读 kb/ 下所有 Markdown，按标题切分（教程 04 课的做法）。"""
    all_docs = []
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )
    for path in sorted(KB_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        docs = splitter.split_text(text)
        for i, doc in enumerate(docs):
            # 把文件名写进 metadata，答案溯源要用
            doc.metadata["source"] = path.name
            doc.metadata["chunk_id"] = i
        all_docs.extend(docs)
    return all_docs


def build_store() -> InMemoryVectorStore:
    """建索引：切分 → 向量化 → 存入 VectorStore（教程 05、06 课）。"""
    if not DASHSCOPE_API_KEY:
        raise RuntimeError("未配置 DASHSCOPE_API_KEY")

    docs = split_all_docs()
    print(f"[1/3] 切分完成，共 {len(docs)} 个文本块")

    embeddings = DashScopeEmbeddings(model=EMBED_MODEL)
    vectorstore = InMemoryVectorStore(embeddings)
    vectorstore.add_documents(docs)   # 教程 06 课：内部自动调 embedding 并存入
    print("[2/3] 向量化并存入 VectorStore 完成")

    with STORE_PATH.open("wb") as f:
        pickle.dump(vectorstore, f)
    print(f"[3/3] 索引已保存到 {STORE_PATH}")
    return vectorstore


def load_store() -> InMemoryVectorStore:
    """加载已建好的索引；不存在就自动建。"""
    if not STORE_PATH.exists():
        return build_store()
    with STORE_PATH.open("rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    n = len(build_store().store)
    print(f"完成，索引 {n} 个文本块")

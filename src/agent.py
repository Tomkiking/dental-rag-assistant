"""LangGraph 问答图：严格按教程第5章的写法。

教程对照：
    01 课  TypedDict 定义 State
    05 课  add_conditional_edges 条件边（路由）
    07 课  init_chat_model 调用大模型

图结构（面试画这张图）：
    START → retrieve → grade →(条件边)→ generate → cite → END
                                     ↘ reject → END
"""
from __future__ import annotations

from typing import Literal, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.constants import END, START
from langgraph.graph import StateGraph

from .config import LLM_MODEL, require_keys
from .retrieval import format_context, is_relevant, retrieve

SYSTEM_PROMPT = """你是口腔诊疗知识助手，只依据提供的资料回答患者问题。
规则：
1. 只使用【参考资料】里的内容，不得编造。
2. 用通俗中文，200 字以内，分点说明。
3. 每个要点后用 [1] [2] 标记来源编号。
4. 资料不足时直接说"资料中未提及，建议咨询医生"。
"""


# ===== 1. State：教程 01 课，用 TypedDict 定义共享数据结构 =====
class GraphState(TypedDict):
    question: str
    results: list      # list[tuple[Document, float]]
    context: str
    sources: list
    relevant: bool
    answer: str
    stage: str


# ===== 2. Node：每个节点是一个函数，接收 state，返回要更新的字段 =====
def retrieve_node(state: GraphState) -> dict:
    """检索节点：调用教程 06 课的检索方法。"""
    results = retrieve(state["question"])
    return {"results": results, "stage": "retrieve"}


def grade_node(state: GraphState) -> dict:
    """判定节点：检索结果是否相关。"""
    relevant = is_relevant(state["results"])
    return {"relevant": relevant, "stage": "grade"}


def generate_node(state: GraphState) -> dict:
    """生成节点：把资料拼进提示词，调用大模型（教程 07 课）。"""
    require_keys()
    context, sources = format_context(state["results"])
    model = init_chat_model(LLM_MODEL)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"【参考资料】\n{context}\n\n【患者问题】\n{state['question']}"),
    ]
    response = model.invoke(messages)
    return {
        "context": context,
        "sources": sources,
        "answer": str(response.content).strip(),
        "stage": "generate",
    }


def reject_node(state: GraphState) -> dict:
    """拒答节点：知识库没有相关内容时不编造。"""
    return {
        "answer": (
            "您好！我是口腔诊疗知识助手，目前只收录了口腔相关的内容，"
            "比如牙周病、根管治疗、种植牙、儿童口腔和拔牙护理。"
            "您问的这个问题我暂时帮不上忙，换个口腔相关的问题试试吧～"
        ),
        "sources": [],
        "stage": "reject",
    }


# ===== 3. 条件边路由函数：教程 05 课，返回下一个节点的名字 =====
def route_after_grade(state: GraphState) -> Literal["generate", "reject"]:
    return "generate" if state["relevant"] else "reject"


# ===== 4. 组装 Graph：教程 01 + 05 课的写法 =====
def build_graph():
    builder = StateGraph(GraphState)

    # 加节点
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade", grade_node)
    builder.add_node("generate", generate_node)
    builder.add_node("reject", reject_node)

    # 连边：START → retrieve → grade
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade")

    # 条件边：grade 之后走 generate 还是 reject
    builder.add_conditional_edges("grade", route_after_grade)

    # 终点
    builder.add_edge("generate", END)
    builder.add_edge("reject", END)

    return builder.compile()


if __name__ == "__main__":
    graph = build_graph()
    for q in ["智齿一定要拔吗", "今天天气怎么样"]:
        result = graph.invoke({"question": q})
        print(f"\n问题：{q} | 阶段：{result['stage']}")
        print(f"答案：{result['answer'][:200]}")
        print(f"来源：{[s['source'] for s in result['sources']]}")

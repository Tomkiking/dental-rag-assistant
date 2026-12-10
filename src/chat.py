"""多轮对话图：教程第5章 09 课（会话记忆）写法 + 问题改写。

教程对照：
    08 课  MessageState 保存消息历史
    09 课  InMemorySaver + thread_id 实现会话记忆
    05 课  add_conditional_edges 条件边

比教程多的一步——问题改写（rewrite）：
    多轮 RAG 的经典坑：用户追问「那要花多少钱呢」，
    单独拿这句话去检索什么也搜不到，因为它依赖上一轮的「种植牙」。
    rewrite 节点结合对话历史，把追问还原成「种植牙要花多少钱」再检索。
    第一轮没有历史时直接跳过改写，不浪费一次 LLM 调用。

图结构（面试画这张图）：
    START → rewrite → retrieve → grade →(条件边)→ generate → END
                                            ↘ reject → END
"""
from __future__ import annotations

from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import END, START
from langgraph.graph import MessagesState, StateGraph

from .config import LLM_MODEL, require_keys
from .retrieval import format_context, is_relevant, retrieve

SYSTEM_PROMPT = """你是口腔诊疗知识助手，只依据提供的资料回答患者问题。
规则：
1. 只使用【参考资料】里的内容，不得编造。
2. 结合对话历史理解「它」「那」等指代，用通俗中文回答，200 字以内。
3. 每个要点后用 [1] [2] 标记来源编号。
4. 资料不足时直接说「资料中未提及，建议咨询医生」。
"""

REWRITE_PROMPT = """你是问题改写器。根据对话历史，把用户最新的问题改写成一个可以独立理解、
不依赖上下文、不含「它/那/这个」等指代的完整问题。
只输出改写后的问题，不要任何解释或前缀。

对话历史：
{history}

最新问题：{question}
"""


# ===== 1. State：继承教程的 MessagesState，messages 字段自带 add_messages =====
class ChatState(MessagesState):
    standalone: str       # 改写后的独立问题，用于检索
    results: list         # 检索结果
    context: str          # 拼好的参考资料
    sources: list         # 引用来源
    relevant: bool        # 是否相关
    answer: str           # 最终答案
    stage: str            # 当前阶段，方便调试展示


# ===== 2. 节点函数 =====
def rewrite_node(state: ChatState) -> dict:
    """问题改写：第一轮直接用原问题；有历史则结合上下文还原指代。"""
    msgs = state["messages"]
    question = msgs[-1].content if msgs else state.get("standalone", "")
    human_turns = [m for m in msgs if isinstance(m, HumanMessage)]

    # 第一轮没有历史，没必要调 LLM 改写
    if len(human_turns) <= 1:
        return {"standalone": question, "stage": "rewrite"}

    require_keys()
    # 只取用户历史提问，不取助手回答。
    # 原因：助手回答里会提到别的主题（比如答"种植牙"时顺带讲了"根管治疗"），
    # 这些词会把改写模型带偏——实测曾把"种植牙多少钱"改写成"根管治疗多少钱"。
    # 指代（"那""它"）指向的是用户问过的主体，所以用户历史就够用了。
    history_lines = [
        f"用户：{m.content}"
        for m in msgs[:-1]
        if isinstance(m, HumanMessage)
    ]
    prompt = REWRITE_PROMPT.format(history="\n".join(history_lines), question=question)
    response = init_chat_model(LLM_MODEL).invoke([HumanMessage(content=prompt)])
    standalone = str(response.content).strip() or question
    return {"standalone": standalone, "stage": "rewritten"}


def retrieve_node(state: ChatState) -> dict:
    """检索节点：用改写后的独立问题检索。"""
    return {"results": retrieve(state["standalone"]), "stage": "retrieve"}


def grade_node(state: ChatState) -> dict:
    """判定节点：检索结果是否相关。"""
    return {"relevant": is_relevant(state["results"]), "stage": "grade"}


def generate_node(state: ChatState) -> dict:
    """生成节点：参考资料放 system，对话历史放 messages，让模型理解指代。"""
    require_keys()
    context, sources = format_context(state["results"])
    system = SystemMessage(content=SYSTEM_PROMPT + "\n\n【参考资料】\n" + context)
    response = init_chat_model(LLM_MODEL).invoke([system] + list(state["messages"]))
    answer = str(response.content).strip()
    # 只把干净的 AIMessage 追加进历史；参考资料不进历史，避免越滚越大
    return {
        "messages": [AIMessage(content=answer)],
        "context": context,
        "sources": sources,
        "answer": answer,
        "stage": "generate",
    }


def reject_node(state: ChatState) -> dict:
    """拒答节点：知识库没有相关内容时不编造。"""
    answer = (
        "您好！我是口腔诊疗知识助手，目前只收录了口腔相关的内容，"
        "比如牙周病、根管治疗、种植牙、儿童口腔和拔牙护理。"
        "您问的这个问题我暂时帮不上忙，换个口腔相关的问题试试吧～"
    )
    return {
        "messages": [AIMessage(content=answer)],
        "answer": answer,
        "sources": [],
        "stage": "reject",
    }


# ===== 3. 条件边路由 =====
def route_after_grade(state: ChatState) -> Literal["generate", "reject"]:
    return "generate" if state["relevant"] else "reject"


# ===== 4. 组装图：共享一个 checkpointer，thread_id 隔离不同会话 =====
_CHECKPOINTER = InMemorySaver()


def build_chat_graph():
    builder = StateGraph(ChatState)
    builder.add_node("rewrite", rewrite_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade", grade_node)
    builder.add_node("generate", generate_node)
    builder.add_node("reject", reject_node)

    builder.add_edge(START, "rewrite")
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges("grade", route_after_grade)
    builder.add_edge("generate", END)
    builder.add_edge("reject", END)

    return builder.compile(checkpointer=_CHECKPOINTER)


def make_config(thread_id: str) -> dict:
    """构造带 thread_id 的调用配置——同一 thread_id 共享一份对话记忆。"""
    return {"configurable": {"thread_id": thread_id}}


def clear_session(thread_id: str) -> None:
    """清空某个会话的记忆（换话题时用）。"""
    _CHECKPOINTER.delete_thread(thread_id)


def get_history(thread_id: str) -> list[dict]:
    """读取某个会话的完整消息历史。"""
    state = build_chat_graph().get_state(make_config(thread_id))
    return [
        {"role": m.type, "content": m.content}
        for m in state.values.get("messages", [])
    ]


if __name__ == "__main__":
    graph = build_chat_graph()
    config = make_config("demo-thread")
    for q in ["种植牙疼不疼", "那大概要花多少钱呢"]:
        result = graph.invoke({"messages": [HumanMessage(content=q)]}, config=config)
        print(f"\n问：{q} | 改写为：{result['standalone']} | 阶段：{result['stage']}")
        print(f"答：{result['answer'][:200]}")
        print(f"历史消息数：{len(result['messages'])}（含本轮问答）")

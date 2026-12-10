"""FastAPI 服务：健康检查、同步问答、SSE 流式问答、检索调试、多轮对话。"""
from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .agent import SYSTEM_PROMPT, build_graph
from .chat import build_chat_graph, clear_session, get_history, make_config
from .config import LLM_MODEL, ROOT, require_keys
from .retrieval import format_context, retrieve

app = FastAPI(title="口腔诊疗知识助手 API（教程版）", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)
    thread_id: str = Field(default="default")  # 会话 ID：同一 ID 共享对话记忆


@app.on_event("startup")
def startup() -> None:
    require_keys()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "dental-rag-course"}


@app.post("/api/ask")
def ask(req: AskRequest) -> dict:
    """同步问答：调用 build_graph().invoke()。"""
    from .agent import GraphState

    result = build_graph().invoke({"question": req.question})
    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "stage": result["stage"],
    }


@app.post("/api/ask/stream")
async def ask_stream(req: AskRequest) -> StreamingResponse:
    """SSE 流式：先发 sources，再逐 token 发 delta，最后 done。"""
    from langchain_core.messages import HumanMessage, SystemMessage

    async def event_stream() -> AsyncIterator[str]:
        graph = build_graph()
        state = graph.invoke({"question": req.question})

        if state["stage"] == "reject":
            yield f"event: sources\ndata: {json.dumps({'sources': []}, ensure_ascii=False)}\n\n"
            for ch in state["answer"]:
                yield f"event: delta\ndata: {json.dumps({'content': ch}, ensure_ascii=False)}\n\n"
            yield "event: done\ndata: {}\n\n"
            return

        context, sources = format_context(state["results"])
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"【参考资料】\n{context}\n\n【患者问题】\n{req.question}"),
        ]
        yield f"event: sources\ndata: {json.dumps({'sources': sources}, ensure_ascii=False)}\n\n"
        model = init_chat_model(LLM_MODEL)
        async for chunk in model.astream(messages):
            if chunk.content:
                yield f"event: delta\ndata: {json.dumps({'content': chunk.content}, ensure_ascii=False)}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/retrieve")
def retrieve_only(req: AskRequest) -> dict:
    """只返回检索结果，方便调试和展示 RAG 中间过程。"""
    results = retrieve(req.question)
    context, sources = format_context(results)
    return {
        "question": req.question,
        "hits": [
            {
                "source": doc.metadata.get("source"),
                "section": doc.metadata.get("H2", doc.metadata.get("H1", "")),
                "text": doc.page_content,
                "score": round(score, 4),
            }
            for doc, score in results
        ],
    }


# ===== 多轮对话接口（教程 09 课：MessagesState + thread_id 会话记忆）=====
@app.post("/api/chat")
def chat(req: ChatRequest) -> dict:
    """多轮同步问答：同一 thread_id 记住之前的对话。"""
    from langchain_core.messages import HumanMessage

    result = build_chat_graph().invoke(
        {"messages": [HumanMessage(content=req.message)]},
        config=make_config(req.thread_id),
    )
    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "standalone_question": result["standalone"],  # 改写后的问题，展示用
        "stage": result["stage"],
        "history_len": len(result["messages"]),
    }


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    """多轮流式问答：先发改写后的问题，再逐 token 发答案，最后 done。"""
    from langchain_core.messages import AIMessageChunk, HumanMessage

    async def event_stream() -> AsyncIterator[str]:
        graph = build_chat_graph()
        config = make_config(req.thread_id)

        # messages 流式模式下，generate 节点会发两类消息：
        #   1) 多个 AIMessageChunk —— 逐 token 的真实流，要转发
        #   2) 最后一个完整 AIMessage —— 节点把答案写入 messages 历史时重复发的一次，
        #      如果也转发，前端就会看到答案出现两遍。所以只认 AIMessageChunk。
        emitted = False
        async for msg, meta in graph.astream(
            {"messages": [HumanMessage(content=req.message)]},
            config=config,
            stream_mode="messages",
        ):
            node = meta.get("langgraph_node")
            if node == "generate" and isinstance(msg, AIMessageChunk) and msg.content:
                emitted = True
                yield f"event: delta\ndata: {json.dumps({'content': msg.content}, ensure_ascii=False)}\n\n"

        # 流结束后取完整状态，把改写后的问题和引用来源一起发回前端
        final = graph.get_state(config).values

        # 兜底：拒答节点不产生 token（它直接返回完整 AIMessage），
        # 所以没有收到任何 chunk 时，把最终答案一次性发出去。
        if not emitted:
            fallback = final.get("answer", "")
            if fallback:
                yield f"event: delta\ndata: {json.dumps({'content': fallback}, ensure_ascii=False)}\n\n"

        yield f"event: meta\ndata: {json.dumps({'standalone': final.get('standalone', ''), 'sources': final.get('sources', []), 'stage': final.get('stage', '')}, ensure_ascii=False)}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/api/chat/history")
def chat_history(thread_id: str = "default") -> dict:
    """查看某个会话的记忆内容——面试演示"AI 记住了上一轮"的证据。"""
    return {"thread_id": thread_id, "messages": get_history(thread_id)}


@app.delete("/api/chat/history")
def chat_clear(thread_id: str = "default") -> dict:
    """清空某个会话的记忆（换话题时用）。"""
    clear_session(thread_id)
    return {"thread_id": thread_id, "cleared": True}


static_dir = ROOT / "static"
if static_dir.exists():
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

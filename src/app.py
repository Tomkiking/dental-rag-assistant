"""FastAPI 服务：健康检查、同步问答、SSE 流式问答、检索调试。"""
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


static_dir = ROOT / "static"
if static_dir.exists():
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

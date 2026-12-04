import uuid
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from rag_pipeline import graph

app = FastAPI(title="Production RAG API")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000, description="Вопрос пользователя")
    session_id: str | None = Field(default=None, description="ID сессии для сохранения истории")


class ChatResponse(BaseModel):
    session_id: str
    answer: str


class ResumeRequest(BaseModel):
    session_id: str
    decision: str = Field(..., pattern="^(yes|no)$", description="yes или no")


@app.get("/")
async def root():
    return {"status": "ok", "docs": "/docs"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}

    try:
        result = await graph.ainvoke(
            {"messages": [{"role": "user", "content": req.message}]},
            config=config,
        )

        if "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            return ChatResponse(
                session_id=session_id,
                answer=f"⏸ PAUSED: {payload['question']} | Request: {payload['request']} — отправьте yes/no на /chat/resume",
            )

        answer = result["messages"][-1].content
        return ChatResponse(session_id=session_id, answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/resume", response_model=ChatResponse)
async def chat_resume(req: ResumeRequest):
    config = {"configurable": {"thread_id": req.session_id}}

    try:
        result = await graph.ainvoke(Command(resume=req.decision), config=config)

        if "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            return ChatResponse(
                session_id=req.session_id,
                answer=f"⏸ PAUSED: {payload['question']} | Request: {payload['request']}",
            )

        answer = result["messages"][-1].content
        return ChatResponse(session_id=req.session_id, answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}

    async def event_generator():
        async for chunk, metadata in graph.astream(
            {"messages": [{"role": "user", "content": req.message}]},
            config=config,
            stream_mode="messages",
        ):
            if getattr(chunk, "content", None):
                yield chunk.content

    return StreamingResponse(
        event_generator(),
        media_type="text/plain; charset=utf-8",
        headers={"X-Session-Id": session_id},
    )
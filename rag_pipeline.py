from dotenv import load_dotenv
from typing import TypedDict, Annotated, Literal, List
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from pydantic import BaseModel, Field
import uuid
from langgraph.types import interrupt, Command
load_dotenv()

KNOWLEDGE = [
    "DOST (Dayanıqlı və Operativ Sosial Təminat) is the Sustainable and Operational Social Provision Agency under Azerbaijan's Ministry of Labour and Social Protection of Population.",
    "DOST was established in 2018 by presidential decree to centralize and modernize public social services.",
    "DOST centers operate on a 'single-window' (one-stop shop) principle, offering over 150 services in social protection, employment, pensions, disability, and social insurance.",
    "The main goals of DOST are transparency, citizen satisfaction, reduced bureaucracy, and fast service delivery.",
    "DOST RİM (DOST Rəqəmsal İnnovasiyalar Mərkəzi / DOST Digital Innovations Center) is the technology and digital transformation arm of the DOST ecosystem.",
    "DOST RİM develops, maintains, and integrates electronic services, databases, and digital infrastructure for the Ministry and DOST centers.",
    "DOST RİM builds e-government platforms (such as e-sosial.az), automates social benefit calculations, and implements AI, data analytics, and cybersecurity solutions.",
    "Together, DOST handles in-person and citizen-facing service delivery, while DOST RİM powers the digital systems and automation behind those services.",
]

vector_store = InMemoryVectorStore(NVIDIAEmbeddings(model="nvidia/nemotron-3.5-embed-1b"))
# список, а не генератор: с генератором у тебя хранилище осталось пустым
vector_store.add_documents([Document(page_content=t) for t in KNOWLEDGE])

import json
import logging
import random
import time
from datetime import datetime, timezone
import asyncio
import random
import time

# Ограничиваем до 3 одновременных запросов к API (защита от 429 Too Many Requests)
logger = logging.getLogger("llm_observability")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)

def log_event(event: dict):
    event["timestamp"] = datetime.now(timezone.utc).isoformat()
    logger.info(json.dumps(event, ensure_ascii=False))

# 2. Инициализация LLM с таймаутом
MODEL_NAME = "nvidia/nemotron-3-ultra-550b-a55b"
llm = init_chat_model(MODEL_NAME, model_provider="nvidia", timeout=60.0)


RATE_LIMIT_SEMAPHORE = asyncio.Semaphore(3)

async def acall_llm(messages, node_name: str, structured_schema=None, max_retries: int = 3, base_delay: float = 1.0):
    target_llm = llm.with_structured_output(structured_schema) if structured_schema else llm
    last_error = None

    for attempt in range(1, max_retries + 1):
        start = time.perf_counter()
        try:
            async with RATE_LIMIT_SEMAPHORE:
                response = await target_llm.ainvoke(messages)

            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            usage = getattr(response, "usage_metadata", None) or {}
            log_event({
                "event": "llm_request_async",
                "status": "ok",
                "node": node_name,
                "model": MODEL_NAME,
                "attempt": attempt,
                "latency_ms": latency_ms,
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
                "total_tokens": usage.get("total_tokens"),
            })
            return response

        except Exception as e:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            last_error = e
            err_str = str(e).lower()
            is_fatal = any(k in err_str for k in ("401", "403", "invalid_api_key", "validation"))

            log_event({
                "event": "llm_request_async",
                "status": "error",
                "node": node_name,
                "model": MODEL_NAME,
                "attempt": attempt,
                "latency_ms": latency_ms,
                "error_type": type(e).__name__,
                "error_message": str(e)[:300],
                "will_retry": (not is_fatal) and (attempt < max_retries),
            })

            if is_fatal or attempt == max_retries:
                break

            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
            await asyncio.sleep(delay)

    raise RuntimeError(f"[{node_name}] Async LLM request failed: {last_error}") from last_error


    
MAX_RETRIES = 2
MIN_SCORE = 0.2   # порог релевантности, подбери под свою модель эмбеддингов

class IntentClassifier(BaseModel):
    message_intent: Literal["chat", "knowledge", "code"] = Field(
        ...,  description=(
            'Choose "knowledge" ONLY if the question is about DOST, DOST RIM, '
            'or social services/social protection (pensions, benefits, disability, employment, e-sosial.az). '
            'Choose "code" if the user asks to write, edit, or debug code. '
            'Choose "chat" for everything else (greetings, casual talk, general knowledge questions not about DOST/social services).'
        ),
    )

class Validation(BaseModel):
    is_valid: bool = Field(..., description="True if the answer is fully supported by the context and answers the question.")
    feedback: str = Field(..., description="If invalid, what is wrong or missing. Empty if valid.")

class State(TypedDict):
    messages: Annotated[list, add_messages]
    message_intent: str | None
    documents: List[str]
    answer: str | None
    is_valid: bool
    feedback: str
    retries: int

async def classify_intent(state: State):
    system_prompt = (
        "You are a strict intent router. Classify the user's message into one of three categories:\n"
        '- "knowledge": ONLY if the user asks about DOST, DOST RIM, or social affairs/social services '
        "(social protection, pensions, disability, employment, social insurance, e-sosial.az).\n"
        '- "code": if the user wants to write, change, or fix code.\n'
        '- "chat": for all other messages, including general questions unrelated to DOST or social services.'
    )
    try:
        result = await acall_llm(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": state["messages"][-1].content},
            ],
            node_name="classify_intent",
            structured_schema=IntentClassifier,
        )
        intent = result.message_intent
    except Exception:
        intent = "chat"

    return {
        "message_intent": intent,
        "documents": [],
        "answer": None,
        "is_valid": False,
        "feedback": "",
        "retries": 0,
    }

async def chat_agent(state: State):
    messages = [{"role": "system", "content": "You are a talkative, kind chatbot for fun. Be nice."}] + state["messages"]
    try:
        response = await acall_llm(messages, node_name="chat_agent")
        content = response.content
    except Exception:
        content = "Sorry, I'm temporarily unavailable. Please try again."
    return {"messages": [{"role": "assistant", "content": content}]}

def code_agent(state: State):
    messages = [{"role": "system", "content": "You are a coding assistant. Help the user with code."}] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [{"role": "assistant", "content": response.content}]}

def retrieve(state: State):
    query = state["messages"][-1].content
    results = vector_store.similarity_search_with_score(query, k=3)
    docs = [doc.page_content for doc, score in results if score >= MIN_SCORE]
    print("QUERY:", query, "| DOCS FOUND:", len(docs))
    return {"documents": docs}

def generate_answer(state: State):
    context = "\n".join(f"- {d}" for d in state["documents"])   
    system = (
        "You are a RAG agent. Answer only using the context below. "
        'If the answer is not in it, say "I don\'t know".\n\n'
        f"Context:\n{context}"
    )
    if state["feedback"]:
        system += f"\n\nYour previous answer was rejected by a reviewer: {state['feedback']}\nFix these problems."
    response = llm.invoke([{"role": "system", "content": system}] + state["messages"])
    return {"answer": response.content}

def validate_answer(state: State):
    context = "\n".join(f"- {d}" for d in state["documents"])
    structured_llm = llm.with_structured_output(Validation)
    result = structured_llm.invoke([
        {"role": "system", "content": "You are a strict reviewer. Check that the answer uses ONLY facts from the context and actually answers the question."},
        {"role": "user", "content": f"Question: {state['messages'][-1].content}\n\nContext:\n{context}\n\nAnswer: {state['answer']}"},
    ])
    retries = state["retries"] + (0 if result.is_valid else 1)
    print("VALID:", result.is_valid, "|", result.feedback)
    return {"is_valid": result.is_valid, "feedback": result.feedback, "retries": retries}

def finalize(state: State):
    # в историю попадает только проверенный ответ
    return {"messages": [{"role": "assistant", "content": state["answer"]}]}

def fallback(state: State):
    return {"messages": [{"role": "assistant", "content": "I don't know. I couldn't find a reliable answer in the knowledge base."}]}

def human_approval(state: State) -> Command[Literal["code_agent", "rejected"]]:
    request = state["messages"][-1].content

    # Здесь граф ставится на паузу. Значение в interrupt() уйдёт наружу,
    # а когда мы вызовем Command(resume=...), оно вернётся в decision.
    decision = interrupt({
        "question": "Approve this code-change request?",
        "request": request,
    })

    if str(decision).strip().lower() in ("y", "yes", "да"):
        return Command(goto="code_agent")
    return Command(goto="rejected")

def rejected(state: State):
    return {"messages": [{"role": "assistant", "content": "Request was rejected by a human reviewer. No changes were made."}]}

def route_after_classify(state: State):
    return state["message_intent"]

def route_after_retrieve(state: State):
    return "generate" if state["documents"] else "fallback"

def route_after_validate(state: State):
    if state["is_valid"]:
        return "finalize"
    if state["retries"] <= MAX_RETRIES:
        return "generate"
    return "fallback"

graph_builder = StateGraph(State)
graph_builder.add_node("classifier", classify_intent)
graph_builder.add_node("chat_agent", chat_agent)
graph_builder.add_node("code_agent", code_agent)
graph_builder.add_node("human_approval", human_approval)   # новый
graph_builder.add_node("rejected", rejected)               # новый
graph_builder.add_node("retrieve", retrieve)
graph_builder.add_node("generate", generate_answer)
graph_builder.add_node("validate", validate_answer)
graph_builder.add_node("finalize", finalize)
graph_builder.add_node("fallback", fallback)

graph_builder.add_edge(START, "classifier")
graph_builder.add_conditional_edges("classifier", route_after_classify, {
    "chat": "chat_agent",
    "knowledge": "retrieve",
    "code": "human_approval",      # условие паузы: запрос на изменение кода
})
graph_builder.add_conditional_edges("retrieve", route_after_retrieve,
    {"generate": "generate", "fallback": "fallback"})
graph_builder.add_edge("generate", "validate")
graph_builder.add_conditional_edges("validate", route_after_validate,
    {"finalize": "finalize", "generate": "generate", "fallback": "fallback"})

# human_approval сам выбирает следующий узел через Command(goto=...)
for node in ("chat_agent", "code_agent", "rejected", "finalize", "fallback"):
    graph_builder.add_edge(node, END)

graph = graph_builder.compile(checkpointer=InMemorySaver())   # checkpointer обязателен для interrupt
config = {"configurable": {"thread_id": str(uuid.uuid4())}}
graph
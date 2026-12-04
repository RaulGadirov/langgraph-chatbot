# LangGraph Chatbot

A simple chatbot built with **LangGraph**, **FastAPI**, **Streamlit** and **NVIDIA AI Endpoints**. It can chat, help with code (after human approval), and answer questions about DOST using a small built-in knowledge base.

> This is a demo project. The knowledge base is a small hand-written sample and is not an official source of DOST information.

## Features

- **Intent routing:** each message is classified as `knowledge`, `code` or `chat`.
- **Self-correcting RAG:** retrieves up to 3 passages, generates an answer from them, then has an LLM reviewer validate it. A rejected answer is regenerated up to 2 times before the assistant falls back to "I don't know".
- **Human-in-the-loop:** code requests pause the graph until a `yes` or `no` decision arrives.
- **Conversation memory:** history is kept per `session_id`.
- **Resilience and logging:** the classifier and chat agent use async calls with a concurrency limit of 3, retries with exponential backoff, and JSON logs of latency and token usage.
- **Two interfaces:** a REST API and a Streamlit chat UI.

## How it works

```mermaid
flowchart TD
    A([User message]) --> B[classifier]
    B -->|chat| C[chat_agent]
    B -->|knowledge| D[retrieve]
    B -->|code| E[human_approval]
    E -->|yes| F[code_agent]
    E -->|no| G[rejected]
    D -->|documents found| H[generate]
    D -->|nothing found| I[fallback]
    H --> J[validate]
    J -->|valid| K[finalize]
    J -->|invalid, retries left| H
    J -->|retries exhausted| I
    C --> L([End])
    F --> L
    G --> L
    I --> L
    K --> L
```

## Tech stack

| Layer | Technology |
| :--- | :--- |
| Orchestration | LangGraph, LangChain |
| LLM | `nvidia/nemotron-3-ultra-550b-a55b` |
| Embeddings | `nvidia/nemotron-3.5-embed-1b` |
| Vector store | `InMemoryVectorStore` |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit, HTTPX |

## Project structure

```text
.
├── app.py              # FastAPI server
├── rag_pipeline.py     # LangGraph graph, knowledge base, RAG, HITL, logging
├── streamlit_app.py    # Streamlit chat UI
├── requirements.txt    # Dependencies
└── .env                # NVIDIA_API_KEY (do not commit)
```

## Getting started

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure

Create a `.env` file in the project root:

```env
NVIDIA_API_KEY=your_nvidia_api_key_here
```

### 3. Run the API

```bash
uvicorn app:app --reload
```

Swagger docs: `http://127.0.0.1:8000/docs`

### 4. Run the UI

In a second terminal with the environment activated:

```bash
streamlit run streamlit_app.py
```

## API

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Health check |
| `POST` | `/chat` | Send a message; may return a paused state awaiting approval |
| `POST` | `/chat/resume` | Resume a paused session with `yes` or `no` |
| `POST` | `/chat/stream` | Stream the response as plain text |

Example:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is DOST RIM?"}'
```

```json
{"session_id": "<uuid>", "answer": "..."}
```

To approve a paused code request:

```bash
curl -X POST http://127.0.0.1:8000/chat/resume \
  -H "Content-Type: application/json" \
  -d '{"session_id": "<uuid>", "decision": "yes"}'
```

## Configuration

Set in `rag_pipeline.py`:

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `MIN_SCORE` | `0.2` | Minimum similarity score for a retrieved passage |
| `MAX_RETRIES` | `2` | Maximum answer regenerations |
| `RATE_LIMIT_SEMAPHORE` | `3` | Concurrent async LLM calls |

## Known limitations

- Sessions and vectors are stored in memory and are lost on restart.
- `/chat/stream` does not filter by graph node, so it can expose internal model output (classifier, validator, unvalidated drafts). It also does not report approval pauses. Use `/chat` for reliable results.
- The code, generation and validation nodes call the LLM directly, without the retry and logging wrapper.

## Roadmap

- Filter streamed output by node and surface approval pauses
- Use the async retry wrapper in all nodes
- Persistent checkpointer and vector database
- Larger, source-cited knowledge base
- Tests and retrieval evaluation

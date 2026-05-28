# Memory Chatbot

A basic, minimal local-only demo chatbot built with FastAPI.

The app keeps recent chat history, stores long-term memories in SQLite, and uses FAISS to retrieve relevant memories when the user asks something related later. It is intended for local demos and learning, not production deployment. It also has a stub LLM mode, so the demo runs locally without an API key.

## What It Does

- Chat with the bot at `POST /chat`
- Save each conversation turn in SQLite
- Extract long-term facts from chat messages
- Store memories with an importance score
- Retrieve relevant memories before generating a reply
- Run with a real OpenAI-compatible API or local stub responses
- Use the browser UI at `/` or API docs at `/docs`

## Project Structure

```text
app/
  api/                 FastAPI routes
  db/                  SQLAlchemy database setup and models
  llm/                 LLM client, stub client, and prompts
  memory/              Recent-message window, SQLite memory CRUD, FAISS store
  schemas/             Pydantic request and response models
  services/            Chat flow and memory logic
  static/              Simple browser UI
frontend/              Main local chat UI
main.py                FastAPI app entry point
```

## Chat Flow

```text
User message
  -> save user message
  -> retrieve relevant saved memories
  -> build prompt from memories + recent messages
  -> call LLM or stub
  -> save assistant message
  -> extract and store new memories
```

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional real LLM config:

```bash
cp .env.example .env
# set LLM_API_KEY or OPENAI_API_KEY in .env or .env.local
```

If `LLM_API_KEY` is empty, the app uses the local stub client.

## Run

```bash
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Open:

- `http://127.0.0.1:8000` for the chat UI
- `http://127.0.0.1:8000/docs` for API docs

This project is local-only by design. It does not include authentication, multi-user security, deployment hardening, or production infrastructure.

## API Examples

Chat:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "My name is Sam."}'
```

Continue a session:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is my name?", "session_id": 1}'
```

List memories:

```bash
curl http://127.0.0.1:8000/memories
```

Add a memory manually:

```bash
curl -X POST http://127.0.0.1:8000/memories \
  -H "Content-Type: application/json" \
  -d '{"memory_text": "I am preparing for AI interviews.", "importance_score": 0.9}'
```

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_API_KEY` / `OPENAI_API_KEY` | empty | Uses stub mode when empty |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible API URL |
| `LLM_MODEL` | `gpt-4o-mini` | Chat model |
| `DATABASE_URL` | `sqlite:///./data/chatbot.db` | SQLite database path |
| `WORKING_MEMORY_WINDOW` | `10` | Recent exchange pairs to include |
| `VECTOR_SEARCH_TOP_K` | `5` | Saved memories to retrieve |
| `EMBEDDING_MODEL` | `hash` | Local hash embeddings; set a sentence-transformers model name if installed |

## Local Smoke Check

```bash
curl http://127.0.0.1:8000/health
```

## Interview Summary

This is a practical memory chatbot:

1. Recent messages provide short-term context.
2. Important user facts are extracted after each reply.
3. Long-term memories are persisted in SQLite.
4. FAISS retrieves relevant memories for later questions.
5. The app still works without paid API calls through the stub LLM.

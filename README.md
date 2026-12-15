<div align="center">

# RAGFlow AI

### Enterprise Knowledge Assistant with RAG, LangGraph, Local Ollama, AWS S3, Pinecone & PostgreSQL

**Document intelligence · Scanned-PDF OCR · Conversational memory · Guardrails · HITL Approvals · Security · Observability**

[Overview](#overview) · [Architecture](#architecture) · [Quick Start](#quick-start) · [Tests](#running-tests) · [API Reference](#api-reference) · [Documentation](#documentation)

</div>

---

## Overview

**RAGFlow AI** is a full-stack company knowledge assistant where **100% of AI inference runs locally through Ollama** (`mxbai-embed-large` for 1024-dim embeddings and `qwen2.5:3b` for grounded chat and streaming). **AWS S3** handles document storage alongside **Pinecone** (`vwani-rag-index`, 1024 dimensions), **Render PostgreSQL**, and **GlassFlow Rius** observability.

## Key Features

| Capability | Description |
| --- | --- |
| Document ingestion | Uploads `.pdf`, `.docx`, `.txt`, `.md`, `.csv`, `.json`, and image files to AWS S3, validates size and magic bytes, extracts text (with local `RapidOCR` fallback for scanned PDFs), chunks, and indexes into Pinecone. |
| Local Ollama AI | Generates 1024-dimensional embeddings via `mxbai-embed-large` and grounded streaming/sync answers via `qwen2.5:3b` (no AWS Bedrock credentials needed). |
| LangGraph workflow | 5-node workflow (`guard → retrieve → generate / no_evidence → validate`) with relevance filtering and source citations. |
| Conversation memory | Persists chat turns in PostgreSQL `chat_messages` and uses recent turns for referential follow-up questions. |
| Guardrails & Security | Input/output guardrails blocking prompt injection and system-prompt/secret leaks, unpublished OpenAPI docs by default, API-key authentication, rate limiting, security headers, and `audit_events` logging. |
| HITL Approvals & Feedback | Interactive Approvals modal in the UI plus PostgreSQL `approvals` and `feedback` endpoints. |
| Observability | GlassFlow Rius (`glassflow-rius`) OpenTelemetry spans for ingestion, retrieval, and Ollama LLM calls. |
| Editorial Web UI | Warm ivory/espresso interface with drag-and-drop upload, indexed document list, HITL review modal, exact error reporting, and live SSE streaming chat. |

## Technology Stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| Backend | Python, FastAPI, Uvicorn | APIs, SSE streaming, security middleware, and UI serving |
| Frontend | HTML, CSS, JavaScript | Warm ivory/espresso editorial interface |
| Orchestration | LangGraph | Stateful 5-node RAG workflow |
| Chat LLM | **Ollama — `qwen2.5:3b`** | Local grounded response generation (`http://localhost:11434/api/chat`) |
| Embeddings | **Ollama — `mxbai-embed-large`** | Local 1024-dim embeddings (`http://localhost:11434/api/embed`) |
| OCR Fallback | RapidOCR + Pillow | Text extraction for scanned PDFs and images |
| Vector database | Pinecone (`vwani-rag-index`) | 1024-dim cosine semantic search |
| Object storage | Amazon S3 (`boto3`) | Raw document storage |
| Relational database | PostgreSQL (Render, `psycopg3`) | `documents`, `feedback`, `audit_events`, `approvals`, `chat_messages` |
| Observability | GlassFlow Rius | AI workflow tracing |

## Architecture

```mermaid
flowchart TD
    U[User / Browser UI] -->|Upload document| API[FastAPI - RAGFlow AI]
    API --> ING[worker/ingest.py]
    ING -->|Store original file| S3[Amazon S3]
    ING -->|Extract text / RapidOCR + chunk| OLL_E[Ollama: mxbai-embed-large 1024d]
    OLL_E -->|Upsert vectors| PC[Pinecone: vwani-rag-index]
    ING -->|Metadata + audit| DB[(Render PostgreSQL)]

    U -->|Ask question| API
    API --> GR[LangGraph RAG + Guardrails + HITL]
    GR -->|Conversation history| DB
    GR -->|Embed query| OLL_E
    GR -->|Similarity search| PC
    GR -->|Generate / stream answer| OLL_C[Ollama: qwen2.5:3b]
    GR -->|Answer + sources| API
    API --> U
    API -.->|Traces| RIUS[GlassFlow Rius]
```

## Repository Structure

```text
.
├── app/
│   ├── main.py                         # FastAPI routes, security, HITL, SSE streaming & UI
│   ├── config.py                       # Pydantic settings (.env configuration)
│   ├── aws.py                          # AWS S3 storage service (no Bedrock)
│   ├── services/
│   │   ├── __init__.py
│   │   └── ollama_service.py           # Centralized Ollama embeddings & chat client
│   ├── db.py                           # PostgreSQL connection(), audit(), and CRUD helpers
│   ├── demo_context.py                 # Single-workspace Principal context
│   ├── vector.py                       # Pinecone 1024-dim verification, upsert & search
│   ├── graph.py                        # LangGraph 5-node RAG workflow
│   ├── rag.py                          # RAGPipeline (sync + streaming)
│   ├── memory.py                       # PostgreSQL conversation history
│   ├── guardrails.py                   # Input/output safety guardrails
│   ├── observability.py                # GlassFlow Rius tracing
│   ├── templates/index.html            # Web UI HTML
│   └── static/
│       ├── css/styles.css              # Warm ivory/espresso editorial styling
│       └── js/app.js                   # Upload, document list, HITL modal & SSE chat client
├── worker/
│   └── ingest.py                       # Upload validation, S3, PDF/DOCX/OCR, chunking & indexing
├── infra/
│   └── schema.sql                      # PostgreSQL schema (5 tables)
├── scripts/
│   └── init_db.py                      # Transactional PostgreSQL schema initializer
├── test/
│   ├── ollama_connection_test.py       # Test 1: Ollama server & model availability
│   ├── ollama_embedding_test.py        # Test 2: mxbai-embed-large 1024d embeddings
│   ├── ollama_chat_test.py             # Test 3: qwen2.5:3b chat & streaming
│   ├── pinecone_ollama_test.py         # Test 4: Pinecone 1024d search & cleanup
│   ├── full_rag_integration_test.py    # Test 5: Full S3 + Ollama + Pinecone + PG + Rius test
│   └── security_test.py                # Test 6: Auth, unpublished docs, guardrails & rate limit
├── docs/
│   ├── SETUP.md
│   ├── 1. Complete_Setup_and_Testing_Guide.md
│   ├── 2. Render_PostgreSQL_VSCode_SQLTools_Setup.md
│   └── 3. RAGFlow_AI_Implementation_Steps.md
├── .dockerignore
├── Dockerfile
├── test.py
├── requirements.txt
└── .env.example
```

## Prerequisites

- Python 3.11+ (tested with Python 3.13)
- [Ollama for Windows](https://ollama.com/download) with `mxbai-embed-large` and `qwen2.5:3b`
- AWS account with an S3 bucket
- Pinecone API key
- PostgreSQL database (Render)
- Optional GlassFlow Rius API key

## Quick Start

### 1. Install Ollama & Pull Models (Windows)

```powershell
# Install Ollama (or use the installer from https://ollama.com/download)
winget install Ollama.Ollama

# Start Ollama if not already running in the Windows tray
ollama serve

# Download both required models
ollama pull mxbai-embed-large
ollama pull qwen2.5:3b

# Verify models
ollama list
```

### 2. Activate Virtual Environment & Install Python Dependencies

```powershell
cd "c:\me\projects\02 Rag_For_Company\Rag_For_Company"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configure `.env`

```powershell
Copy-Item .env.example .env
```

Update `.env` with your AWS S3, Pinecone, PostgreSQL, and Rius credentials while keeping the Ollama section:

```dotenv
OLLAMA_BASE_URL=http://localhost:11434
EMBEDDING_PROVIDER=ollama
OLLAMA_EMBED_MODEL=mxbai-embed-large
EMBED_DIM=1024

CHAT_PROVIDER=ollama
OLLAMA_CHAT_MODEL=qwen2.5:3b
OLLAMA_TEMPERATURE=0.3
OLLAMA_NUM_PREDICT=1024
```

### 4. Initialize PostgreSQL

```powershell
python scripts/init_db.py
```

### 5. Run RAGFlow AI

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open **http://127.0.0.1:8000** (API schema docs stay unpublished by default; set `EXPOSE_API_DOCS=true` only in local development if needed).

## Run with Docker

```powershell
docker build -t ragflow-ai:local .
docker run --rm --name ragflow-ai --env-file .env -p 8000:8000 ragflow-ai:local
```

*(When running in Docker on Windows/macOS against Ollama on the host, set `OLLAMA_BASE_URL=http://host.docker.internal:11434`.)*

## Running Tests

```powershell
python test/ollama_connection_test.py
python test/ollama_embedding_test.py
python test/ollama_chat_test.py
python test/pinecone_ollama_test.py
python test/full_rag_integration_test.py
python test/security_test.py
```

## API Reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Web application UI |
| `GET` | `/health` | Health check (Ollama, Pinecone, PostgreSQL, S3) |
| `GET` | `/health/live` | Liveness check |
| `GET` | `/health/ready` | Database readiness check |
| `POST` | `/api/documents/upload` | Upload, validate, extract (with OCR fallback), embed, and index |
| `GET` | `/api/documents` | List ingested documents |
| `DELETE` | `/api/documents/{document_id}` | Delete document from Pinecone, S3, and PostgreSQL |
| `POST` | `/api/chat` | Synchronous RAG answer |
| `POST` | `/api/chat/stream` | SSE streaming RAG answer |
| `GET` | `/api/sessions/{session_id}/messages` | Retrieve conversation history |
| `POST` | `/api/feedback` | Save answer feedback |
| `GET` | `/api/approvals` | List HITL approval requests |
| `POST` | `/api/approvals/{approval_id}/decision` | Record HITL approval decision |
| `GET` | `/api/admin/metrics` | Document and feedback counts |
| `GET` | `/api/admin/guardrails` | Guardrail block counts |

## Pinecone Migration & Re-Indexing Notes

- `app/vector.py` verifies that `vwani-rag-index` has **`1024` dimensions** and **`cosine`** metric before inserting or searching, and **never deletes an existing index automatically**.
- Never mix vectors from different embedding models inside the same index. Use `worker.ingest.reindex_documents_from_s3()` to re-embed existing S3 documents with `mxbai-embed-large` while preserving document IDs and metadata.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `Cannot connect to Ollama` | Run `ollama serve` or launch the Ollama app; verify `http://localhost:11434/api/tags` responds |
| `Model ... is not downloaded` | Run `ollama pull mxbai-embed-large` and `ollama pull qwen2.5:3b` |
| Pinecone dimension mismatch | Verify index dimension is `1024` (`cosine`); do not mix embeddings from other providers |
| Database connection fails | Verify `DATABASE_URL` in `.env` uses Render's External Database URL |
| Scanned PDF slow to upload | `RapidOCR` runs locally per page for image-only PDFs; allow ~1–2 minutes for multi-page scans |

## Documentation

- [docs/SETUP.md](docs/SETUP.md) — Quick setup checklist
- [docs/1. Complete_Setup_and_Testing_Guide.md](docs/1.%20Complete_Setup_and_Testing_Guide.md) — Full environment, Ollama, AWS S3, Pinecone, PostgreSQL, and Rius walkthrough
- [docs/2. Render_PostgreSQL_VSCode_SQLTools_Setup.md](docs/2.%20Render_PostgreSQL_VSCode_SQLTools_Setup.md) — Connecting VS Code SQLTools to Render PostgreSQL
- [docs/3. RAGFlow_AI_Implementation_Steps.md](docs/3.%20RAGFlow_AI_Implementation_Steps.md) — Step-by-step module architecture overview

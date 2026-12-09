# RAG_For_Company

Production-ready Retrieval-Augmented Generation (RAG) system powered by **local Ollama** for AI inference (`mxbai-embed-large` embeddings + `qwen2.5:3b` chat), **AWS S3** for document storage, **Pinecone** (`vwani-rag-index`, 1024 dimensions) for vector similarity search, **PostgreSQL** for relational metadata and chat history, and **GlassFlow Rius** for OpenTelemetry observability.

## Architecture

```text
Document Upload → AWS S3 → Text Extraction → Chunking
  → Ollama Embeddings (mxbai-embed-large, 1024d) → Pinecone (vwani-rag-index)
  → Similarity Search → Retrieved Context → Ollama Chat (qwen2.5:3b) → Final Response
```

- **AI Inference**: 100% local via Ollama (no AWS Bedrock calls or Bedrock credentials required).
- **Document Storage**: AWS S3 (`boto3`).
- **Vector Store**: Pinecone (`1024`-dimensional cosine index).
- **Relational Store**: PostgreSQL (`psycopg3`).
- **Observability**: GlassFlow Rius (`glassflow-rius`).

---

## 1. Install Ollama on Windows

1. Download the official Windows installer from [https://ollama.com/download](https://ollama.com/download) and run `OllamaSetup.exe`.
2. Or install via `winget` in PowerShell:
   ```powershell
   winget install Ollama.Ollama
   ```
3. Verify the installation:
   ```powershell
   ollama --version
   ```

## 2. Download Required Models

Pull both the embedding model and the chat model locally:

```powershell
ollama pull mxbai-embed-large
ollama pull qwen2.5:3b
```

Verify both models are downloaded:

```powershell
ollama list
```

Expected models:
- `mxbai-embed-large:latest` (1024-dimensional embeddings via `http://localhost:11434/api/embed`)
- `qwen2.5:3b` (chat & streaming responses via `http://localhost:11434/api/chat`)

## 3. Start the Ollama Service

On Windows, Ollama usually runs automatically as a tray service on `http://localhost:11434`. If it is not running, start it in a terminal:

```powershell
ollama serve
```

Verify the API responds:

```powershell
Invoke-RestMethod http://localhost:11434/api/tags
```

## 4. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

```powershell
Copy-Item .env.example .env
```

Required AI inference settings in `.env`:

```env
OLLAMA_BASE_URL=http://localhost:11434
EMBEDDING_PROVIDER=ollama
OLLAMA_EMBED_MODEL=mxbai-embed-large
EMBED_DIM=1024

CHAT_PROVIDER=ollama
OLLAMA_CHAT_MODEL=qwen2.5:3b
OLLAMA_TEMPERATURE=0.3
OLLAMA_NUM_PREDICT=1024
```

Keep your existing AWS S3 (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `S3_BUCKET`), Pinecone (`PINECONE_API_KEY`, `PINECONE_INDEX_NAME=vwani-rag-index`), PostgreSQL (`DATABASE_URL`), and Rius (`RIUS_API_KEY`, `RIUS_SERVICE_NAME`) values in `.env`. Never commit `.env` (it is listed in `.gitignore`).

## 5. Install Python Dependencies

Activate the virtual environment and install dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Initialize the PostgreSQL schema (`documents`, `chat_sessions`, `chat_messages`):

```powershell
python scripts/init_db.py
```

## 6. Pinecone Index & Re-Indexing Notes

- The Pinecone index `vwani-rag-index` must use **`1024` dimensions** with **`cosine`** metric.
- `app/vector.py` verifies the existing index dimension before inserting or querying vectors and **never deletes an existing index automatically**.
- If migrating an index that previously held vectors from a different embedding model (such as Bedrock Titan), do **not** mix old vectors with `mxbai-embed-large` vectors. Clear/recreate the index manually if its dimension differs, or re-embed existing S3 documents via `worker.ingest.reindex_documents_from_s3()`, which preserves document IDs and metadata.

## 7. Run Individual Tests

Make sure Ollama is running (`ollama serve`) and `.env` is configured, then run each verification script from the project root:

```powershell
# Test 1: Ollama connection & downloaded models
python test/ollama_connection_test.py

# Test 2: mxbai-embed-large embeddings (1024 dims, batching, error handling)
python test/ollama_embedding_test.py

# Test 3: qwen2.5:3b chat generation, context grounding & streaming
python test/ollama_chat_test.py

# Test 4: Pinecone 1024-dim verification, upsert, similarity search & cleanup
python test/pinecone_ollama_test.py

# Test 5: Full RAG pipeline (S3 -> chunk -> Ollama embed -> Pinecone -> qwen2.5:3b -> PostgreSQL -> Rius)
python test/full_rag_integration_test.py
```

## 8. Start the Complete RAG Application

Start the FastAPI web server:

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open [http://localhost:8000](http://localhost:8000) in your browser to upload documents (`.txt`, `.md`, `.csv`, `.json`, `.pdf`, `.docx`), inspect indexed documents, and chat with streaming responses.

Useful API endpoints:
- `GET /health` — Health check for Ollama, Pinecone, PostgreSQL, S3, and Rius.
- `POST /api/documents/upload` — Upload and index a document.
- `GET /api/documents` — List indexed documents.
- `DELETE /api/documents/{document_id}` — Remove a document from Pinecone, S3, and PostgreSQL.
- `POST /api/chat` — Synchronous RAG chat endpoint.
- `POST /api/chat/stream` — Server-Sent Events (SSE) streaming RAG chat endpoint.

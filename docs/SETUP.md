# Setup & Migration Guide (AWS Bedrock -> Local Ollama)

Refer to [README.md](../README.md) for the complete installation, configuration, testing, and startup instructions.

## Quick Verification Checklist

1. Ollama running on `http://localhost:11434`.
2. `mxbai-embed-large` and `qwen2.5:3b` pulled locally (`ollama list`).
3. `.env` populated with Ollama, AWS S3, Pinecone, PostgreSQL, and Rius variables.
4. `python scripts/init_db.py` executed to ensure PostgreSQL tables exist.
5. All five test scripts in `test/` executed and passing.
6. `uvicorn app.main:app --reload` running cleanly with `GET /health` returning `"status": "healthy"`.

# UPSC Chat — Minimal Scaffold

This workspace was reinitialized to a minimal scaffold for a UPSC-focused ChatGPT-like platform.

Structure:

- `backend/` — FastAPI backend with a simple chat endpoint and RAG-ready stubs.
- `ingest/` — example ingestion scripts (PYQs, notes, newspaper RSS).
- `vector-db/` — example script to build embeddings and a FAISS index.
- `frontend/` — minimal React chat UI scaffold.
- `docs/` — project documentation and run instructions.

IMPORTANT: This is a starting point. You will need to install Python/Node dependencies and provide API keys (OpenAI or other) to enable embeddings/LLM features.

Next steps (recommended):
1. Create a Python virtualenv and install backend dependencies.
2. Provide data (notes, PYQs, newspapers) under `data/` or configure ingestion scripts.
3. Build embeddings and an index using `vector-db/build_index.py`.
4. Run backend and frontend; open the chat UI and try queries.

For help, ask me to continue setting up specific components (OpenAI integration, scheduler for newspaper ingestion, or full-featured frontend).
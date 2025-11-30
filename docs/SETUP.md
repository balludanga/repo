# Setup and run (local)

1. Backend

- Create a Python virtualenv and install requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

- Run the backend:

```bash
cd backend
./start-backend.sh
```

The backend will start on port 8000 and expose `/chat`.

2. Ingest

Place your PYQs and notes under `data/pyqs/` as `.txt` or `.md` files and run:

```bash
python ingest/pyq_ingest.py
```

This produces `data/processed/pyqs.jsonl` ready for embedding.

3. Build vector index

Install `sentence-transformers` and `faiss-cpu` via pip (already in `requirements.txt`) and run:

```bash
python vector-db/build_index.py
```

4. Frontend

Install node dependencies and start the app:

```bash
cd frontend
npm install
npm run dev
```

Then open the URL printed by Vite (commonly `http://localhost:5173`).

Notes

- To enable LLM answers, set `OPENAI_API_KEY` in your environment and expand `backend/app/main.py` to call OpenAI with retrieved contexts.
- This scaffold is intentionally minimal; let me know which parts you'd like me to expand (automated newspaper ingestion, async streaming responses, authentication, or hosted deployment).
 
5. Newspaper ingestion (RSS)

- Add RSS feed URLs to `ingest/FEEDS` inside `ingest/rss_ingest.py` or create a `ingest/feeds.txt` (one URL per line) and update the script to read it.
- Run the ingestion once:

```bash
python ingest/rss_ingest.py
```

- To run ingestion regularly, start the scheduler:

```bash
python ingest/scheduler.py
```

 The scheduler performs an initial ingestion at startup and then runs every 24 hours. For testing you can change the interval in `ingest/scheduler.py`.

Feed management

- Edit `ingest/feeds.txt` to add or remove feed URLs (one per line). Comments allowed with `#`.
- Or use the management helper:

```bash
python ingest/manage_feeds.py list
python ingest/manage_feeds.py add https://example.com/rss
python ingest/manage_feeds.py remove https://example.com/rss
```

Auto-rebuild index

When `ingest/rss_ingest.py` finds new articles it will automatically call `vector-db/build_index.py` to rebuild the embeddings/index. This keeps the vector index up-to-date after ingestion.
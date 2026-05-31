# Ask My Docs — Production-Grade RAG System

> Hybrid retrieval (BM25 + vector search) · Cross-encoder reranking · Conversation memory · Citation highlighting · Offline Ragas evaluation · CI-gated quality gate

---

## Quick Start

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Pull a model with Ollama
ollama pull llama3

# 3. Ingest your documents
python ingestion/ingest.py --path ./your-docs/

# 4. Start the API
uvicorn api.server:app --reload

# 5. Start the UI (separate terminal)
cd ui && npm install && npm run dev
# → http://localhost:3000

# 6. Run eval manually
python eval/eval_pipeline.py
python eval/ragas_scorer.py
pytest eval/ci_eval.py -v
```

---

## Architecture

```
Raw docs → Chunker → Embedder ──→ ChromaDB (vector)
                              └──→ BM25 index

Query → Query Rewriter (LangGraph)
      → BM25 search ─┐
      → Vector search─┴→ RRF merge → Cross-encoder rerank → top-5 chunks
                                                           → LLM (Ollama)
                                                           → Citation mapper
                                                           → Session store
```

### Layers

| Layer | What it does |
|---|---|
| **Ingestion** | PDF/MD/TXT → 512-token chunks → BAAI/bge-large embeddings → ChromaDB + BM25 |
| **Memory** | SQLite/Redis session store + LangGraph query rewriter (resolves pronouns) |
| **Retrieval** | BM25 + vector each return top-20 → RRF merge → cross-encoder rerank → top-5 |
| **Generation** | Ollama (Llama3/Mistral) with strict context-only system prompt |
| **Citations** | Sentence-level cosine similarity maps each answer sentence to source chunk |
| **Eval/CI** | Ragas faithfulness/relevancy/recall scored on golden dataset; GitHub Actions blocks failing PRs |

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `llama3` | Ollama model name |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `SESSION_BACKEND` | `sqlite` | `sqlite` or `redis` |
| `SQLITE_DB_PATH` | `data/sessions.db` | SQLite file path |
| `REDIS_HOST` | `localhost` | Redis host (if using Redis) |
| `REDIS_PORT` | `6379` | Redis port |
| `CHROMA_DIR` | `data/chroma` | ChromaDB persistence directory |
| `CHROMA_COLLECTION` | `ask_my_docs` | ChromaDB collection name |
| `MAX_HISTORY_TURNS` | `5` | Conversation turns to include in query rewriting |

---

## Project Structure

```
ask-my-docs/
├── ingestion/
│   ├── chunker.py          # RecursiveCharacterTextSplitter, 512 tokens, 50 overlap
│   ├── embedder.py         # BAAI/bge-large-en-v1.5, normalized 1024-d vectors
│   ├── bm25_builder.py     # rank_bm25 index builder + pickle persistence
│   └── ingest.py           # CLI orchestrator: chunk → embed → store
│
├── memory/
│   ├── session_store.py    # SQLite (dev) / Redis (prod), turn-level history
│   └── query_rewriter.py   # LangGraph node — pronoun resolution via LLM
│
├── retrieval/
│   ├── vector_store.py     # ChromaDB wrapper, cosine similarity search
│   ├── bm25_retriever.py   # BM25Okapi lexical search
│   ├── hybrid.py           # Reciprocal Rank Fusion (RRF k=60)
│   └── reranker.py         # ms-marco-MiniLM-L-6-v2 cross-encoder, top-5
│
├── generation/
│   ├── prompts.py          # System prompt: answer only from context
│   ├── generator.py        # LangChain → Ollama, streaming + non-streaming
│   └── citation_mapper.py  # Sentence-level cosine sim → chunk mapping
│
├── graph/
│   └── rag_graph.py        # LangGraph StateGraph: rewrite→retrieve→rerank→generate→map→save
│
├── api/
│   └── server.py           # FastAPI + SSE streaming, upload, documents, history
│
├── ui/
│   ├── src/App.jsx         # Split-panel layout
│   ├── src/UploadPanel.jsx # Drag-drop upload + file list
│   ├── src/ChatPanel.jsx   # Multi-turn SSE chat + citation hover
│   ├── src/SourcePreview.jsx # Citation popup on hover
│   └── src/index.css       # Dark theme styles
│
├── eval/
│   ├── golden_dataset.json # Hand-curated Q&A pairs (edit these!)
│   ├── eval_pipeline.py    # Runs RAG over golden set
│   ├── ragas_scorer.py     # Computes Ragas metrics
│   └── ci_eval.py          # pytest assertions (faithfulness≥0.80, relevancy≥0.75, recall≥0.70)
│
└── .github/workflows/eval.yml  # GitHub Actions: runs on every PR to main
```

---

## Ragas Quality Thresholds

| Metric | Threshold | What it catches |
|---|---|---|
| `faithfulness` | ≥ 0.80 | Hallucinations — LLM inventing facts not in docs |
| `answer_relevancy` | ≥ 0.75 | Off-topic answers, topic drift |
| `context_recall` | ≥ 0.70 | Retrieval failures — right doc never surfaced |

Edit `THRESHOLDS` in `eval/ci_eval.py` to tighten or loosen.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/ask` | Non-streaming RAG query |
| `GET` | `/ask/stream?question=...` | SSE streaming RAG query |
| `POST` | `/upload` | Upload and ingest a document |
| `GET` | `/documents` | List ingested documents with chunk counts |
| `GET` | `/history` | Get conversation history for session |
| `DELETE` | `/session` | Clear session history |

Pass `X-Session-ID` header to maintain conversation context across requests.

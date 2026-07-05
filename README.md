# Habeas — Local Indian-Law RAG (LM Studio + Qdrant)

> **What's new in this build** — an agent layer on top of the RAG pipeline:
>
> | Feature | Where |
> |---|---|
> | **Conversational memory** (the app remembers the thread per session) | `backend/memory.py` |
> | **Follow-ups** — "the above comes under which article?" is rewritten to a standalone query, then answered via the **vector DB + RAG pipeline** | `rag_engine.rewrite_followup` + `backend/agent.py` |
> | **Skills** — routed capabilities (`classify_article`, `article_lookup`, `define_term`, `general_qa`), each grounded in retrieval | `backend/skills.py` |
> | **Voice** — speak answers (TTS) and ask by mic (STT), fully in-browser | `frontend/app.js` + `index.html` |
> | **MCP server** — exposes the RAG as tools for Claude Desktop / other clients | `backend/mcp_server.py` |
> | **"Not more than 50m should cross"** — a lifetime ceiling of 50,000,000 tokens crossing into the LLM, plus a per-request context cap | `MAX_CROSS_TOKENS`, `MAX_CONTEXT_CHARS` in `config.py` |
>
> **How the follow-up flow stays inside RAG:** memory is only used to *rewrite*
> a context-dependent question into a standalone one. That rewritten query is
> then embedded and sent to Qdrant like any other — the answer always comes from
> retrieved passages, never from memory alone.
>
> **Run the MCP server** (needs `pip install mcp`, already in requirements):
> ```bash
> cd backend && python mcp_server.py     # stdio transport
> ```
> Tools exposed: `ask_law`, `search_law`, `which_article`, `list_skills`, `budget_status`.
>
> **New API endpoints:** `/api/skills`, `/api/memory/{session_id}`,
> `/api/session/clear`. `/api/query` now takes an optional `session_id` and
> returns `skill`, `used_followup`, and `rewritten_query`. `/api/stats` now
> reports `voice`, `skills_enabled`, and the token `budget`.



A retrieval-augmented-generation app that answers questions about Indian law and
**cites the exact passage** behind every answer — running entirely on your
laptop. Nothing leaves your machine.

- **Embeddings + LLM:** [LM Studio](https://lmstudio.ai) serving
  `text-embedding-nomic-embed-text-v1.5` and `qwen2.5-0.5b-instruct` (0.5B params).
- **Vector database:** [Qdrant](https://qdrant.tech) in Docker.
- **Corpus:** the Constitution of India / Bharatiya Nyaya Sanhita, ingested from PDF.
- **UI:** a polished, responsive web frontend with clickable citations.

---

## The requirements, mapped to this project

| Requirement | Where it's handled |
|---|---|
| Create a RAG application | whole project |
| Research tokens / embeddings / vector db | this README (below) |
| Correct embedding model for the LLM | `nomic-embed-text-v1.5`, with task prefixes — see below |
| Download Constitution/BNS PDF → vector db | `backend/ingest_pdf.py` |
| RAG pipeline from vector db to the LLM | `backend/rag_engine.py` |
| Answer from the latest data in the vector db | retrieval always reads live from Qdrant |
| Local LLM < 1B params via LM Studio | `qwen2.5-0.5b-instruct` (0.5B) |
| Use Qdrant | `QDRANT_URL=http://localhost:6333` |

---

## Quick research primer (requirement #2)

**Tokens** are the pieces a model reads text in — roughly word fragments. Both
the embedding model and the LLM have token limits, which is why long documents
are split into *chunks* before indexing.

**Embeddings** turn a chunk of text into a vector (a list of numbers) that
captures its meaning, so that semantically similar texts sit close together.
`nomic-embed-text-v1.5` outputs **768-dimensional** vectors.

**A vector database (Qdrant)** stores those vectors and, given a query vector,
finds the nearest ones fast (here, by cosine similarity). That nearest-neighbour
search *is* the "retrieval" in RAG.

**"Correct embedding model for the LLM you use" — the important nuance.**
The embedding model and the generation LLM are **independent**. `qwen2.5-0.5b`
never sees the vectors; it only reads the text passages that retrieval returns.
So you do *not* need an embedding model from the same family as the LLM. What
actually matters:

1. **Consistency** — use the *same* embedding model to index and to query. Mixing
   models makes the vectors incomparable.
2. **Dimension match** — the Qdrant collection's vector size must equal the
   model's output (768 for nomic). This app detects the dimension automatically
   and rebuilds the collection if you switch models.
3. **Correct usage of that model** — `nomic-embed-text` was trained with task
   prefixes. Documents must be embedded with `search_document:` and queries with
   `search_query:`. This app adds them automatically (`NOMIC_PREFIXES=true`), and
   it measurably improves retrieval. This is the real "using it correctly" step.

---

## Setup

### 1. Qdrant (Docker)
You already have it running. Otherwise:
```bash
docker compose up -d          # dashboard at http://localhost:6333/dashboard
```

### 2. LM Studio
1. Download and load both models (they show under **Loaded Models**):
   - `text-embedding-nomic-embed-text-v1.5`
   - `qwen2.5-0.5b-instruct`
2. Open the **Developer / Local Server** tab and click **Start Server**. It
   listens on `http://localhost:1234/v1` (OpenAI-compatible).

If your model ids differ, copy them into `.env` (`EMBED_MODEL`, `LLM_MODEL`).

### 3. Run the app
```bash
cd rag-law-qdrant
./run.sh                       # then open http://localhost:8000
```
`run.sh` makes a virtualenv, installs deps, copies `.env`, and starts the server.
On first run it seeds a few sample passages so you can test immediately; ingest
the full PDF next for real coverage.

Manual start (Windows):
```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
cd backend && uvicorn main:app --reload --port 8000
```

---

## Ingest the Constitution (requirement #3)

The official **Constitution of India (as on 1st May, 2024)** PDF is already
bundled at `backend/data/constitution_of_india_2024.pdf` (402 pages). With
Qdrant and LM Studio running, load it with a single command:

```bash
cd backend
python ingest_pdf.py --reset
```

That drops the sample data and ingests the whole Constitution — about **1,324
chunks**, each embedded locally by LM Studio, so it takes a few minutes on a
0.5B-class machine. Each page is stored with a `Page N` label, so answers cite
the page they came from.

To ingest a different document (e.g. the BNS) instead, pass a path or URL:

```bash
python ingest_pdf.py ~/Downloads/bns_2023.pdf --title "Bharatiya Nyaya Sanhita, 2023" --reset
# or straight from a URL:
python ingest_pdf.py "https://…/bns_2023.pdf" --title "Bharatiya Nyaya Sanhita, 2023"
```

Official sources for other texts: India Code (`indiacode.nic.in`) or the
Legislative Department (`legislative.gov.in`).

Then ask questions in the UI at `http://localhost:8000`, or via curl:
```bash
curl -s localhost:8000/api/query -H 'Content-Type: application/json' \
  -d '{"question":"What does Article 21 protect?"}' | python -m json.tool
```

---

## How the pipeline works (requirements #4–5)

```
PDF ─▶ extract text (pypdf) ─▶ chunk ─▶ embed (LM Studio: nomic)
                                                     │
                                                     ▼
   your question ─▶ embed as search_query ─▶  Qdrant  ◀─ upsert vectors
                                                     │  (top-K nearest)
                                                     ▼
                          passages ─▶ qwen2.5-0.5b (LM Studio) ─▶ cited answer
```

Every query embeds your question, pulls the top-K nearest chunks live from
Qdrant, and passes only those to the LLM with instructions to answer solely from
them and cite `[1]`, `[2]`… The UI turns those markers into chips that jump to
the matching source. Because retrieval reads Qdrant on every request, answers
always reflect the latest data in the database.

## API

| Method | Path | Body |
|---|---|---|
| GET | `/api/health` | — |
| GET | `/api/stats` | readiness, models, chunk count, vector dim |
| POST | `/api/query` | `{"question": "...", "top_k": 4}` |
| POST | `/api/ingest` | `{"title","text","section"}` |
| POST | `/api/reset` | wipe and re-seed samples |

## Tuning for a small model

`qwen2.5-0.5b` is tiny, so retrieval quality carries the answer. If answers feel
thin, in `.env` try raising `TOP_K` to 5–6, or lowering `CHUNK_CHARS` so each
passage is tighter. A larger LLM in LM Studio (still under your limit) also helps.

## Notes

- **Run ingestion against the Qdrant server, not embedded mode, while the web app
  is up.** Embedded Qdrant (the `QDRANT_URL`-blank fallback) allows only one
  client per data folder, so `ingest_pdf.py` and `uvicorn` can't share it at the
  same time. With the Docker server (the default here) both connect concurrently
  with no conflict.
- The seeded sample passages are simplified summaries for demonstration — **not**
  verbatim law and **not** legal advice. Ingest the official PDF for real use.
- Everything runs locally: LM Studio for both models, Qdrant for vectors. No
  external API and no data leaving your machine.

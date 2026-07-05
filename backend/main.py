"""FastAPI application exposing the RAG engine and serving the frontend.

The engine is initialised lazily so the server starts even when LM Studio or
Qdrant aren't ready yet — the UI then shows a clear message instead of the
whole process failing.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import settings
from rag_engine import CROSS_BUDGET, RagEngine
from sample_data.legal_docs import SAMPLE_DOCS
from agent import Agent
from memory import memory
from skills import describe_skills

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(title="Indian Law RAG API", version="2.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

_engine: RagEngine | None = None
_agent: Agent | None = None
_last_error: str | None = None


def get_engine() -> RagEngine:
    """Build (and cache) the engine on first use. Seeds samples if empty."""
    global _engine, _agent, _last_error
    if _engine is not None:
        return _engine
    try:
        eng = RagEngine()
        if eng.count() == 0:
            eng.ingest_many(SAMPLE_DOCS)
        _engine, _agent, _last_error = eng, Agent(eng), None
        return eng
    except Exception as exc:  # noqa: BLE001
        _last_error = str(exc)
        raise


def get_agent() -> Agent:
    get_engine()  # ensures _agent is built
    assert _agent is not None
    return _agent


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class QueryIn(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)
    session_id: str = Field(default="default", min_length=1, max_length=128)


class DocIn(BaseModel):
    title: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    section: str = ""


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/stats")
def stats():
    base = {
        "collection": settings.COLLECTION,
        "embed_model": settings.EMBED_MODEL,
        "llm_model": settings.LLM_MODEL,
        "lmstudio": settings.LMSTUDIO_BASE_URL,
        "qdrant": settings.QDRANT_URL or f"embedded ({settings.QDRANT_PATH})",
        "voice": {
            "enabled": settings.VOICE_ENABLED,
            "tts": settings.VOICE_TTS,
            "stt": settings.VOICE_STT,
        },
        "skills_enabled": settings.SKILLS_ENABLED,
        "budget": {
            "limit": CROSS_BUDGET.limit,
            "spent": CROSS_BUDGET.spent,
            "remaining": CROSS_BUDGET.remaining(),
        },
    }
    try:
        eng = get_engine()
        return {**base, "ready": True, "chunks": eng.count(), "dim": eng.dim, "error": None}
    except Exception:  # noqa: BLE001
        return {**base, "ready": False, "chunks": 0, "dim": None, "error": _last_error}


@app.post("/api/query")
def query(body: QueryIn):
    try:
        agent = get_agent()
    except Exception:  # noqa: BLE001
        return {"answer": _last_error, "generated": False, "sources": []}
    res = agent.handle(body.session_id, body.question, body.top_k)
    result = res.answer
    return {
        "answer": result.answer,
        "generated": result.generated,
        "skill": res.skill,
        "used_followup": res.used_followup,
        "rewritten_query": res.rewritten_query if res.used_followup else None,
        "sources": [
            {
                "n": i + 1,
                "title": s.title,
                "section": s.section,
                "text": s.text,
                "score": s.score,
            }
            for i, s in enumerate(result.sources)
        ],
    }


@app.get("/api/skills")
def list_skills():
    return {"skills": describe_skills(), "enabled": settings.SKILLS_ENABLED}


@app.post("/api/session/clear")
def clear_session(body: QueryIn | None = None, session_id: str = "default"):
    sid = body.session_id if body and body.session_id else session_id
    memory.clear(sid)
    return {"status": "cleared", "session_id": sid}


@app.get("/api/memory/{session_id}")
def get_memory(session_id: str):
    return {
        "session_id": session_id,
        "turns": [
            {"question": t.question, "answer": t.answer, "articles": t.articles}
            for t in memory.history(session_id)
        ],
    }


@app.post("/api/ingest")
def ingest(body: DocIn):
    try:
        eng = get_engine()
    except Exception:  # noqa: BLE001
        raise HTTPException(503, _last_error or "Engine unavailable")
    added = eng.add_document(body.title, body.text, body.section)
    return {"added_chunks": added, "total_chunks": eng.count()}


@app.post("/api/reset")
def reset():
    try:
        eng = get_engine()
    except Exception:  # noqa: BLE001
        raise HTTPException(503, _last_error or "Engine unavailable")
    eng.reset()
    eng.ingest_many(SAMPLE_DOCS)
    return {"status": "reset", "total_chunks": eng.count()}


# --------------------------------------------------------------------------- #
# Frontend
# --------------------------------------------------------------------------- #
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    def index():
        return FileResponse(FRONTEND_DIR / "index.html")

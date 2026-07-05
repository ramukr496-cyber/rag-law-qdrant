"""Central configuration, read from environment variables (.env supported)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    # --- LM Studio (OpenAI-compatible local server) -----------------------
    # Start LM Studio, load both models, and click "Start Server".
    LMSTUDIO_BASE_URL: str = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
    LMSTUDIO_API_KEY: str = os.getenv("LMSTUDIO_API_KEY", "lm-studio")  # any non-empty string

    # Model identifiers exactly as they appear in LM Studio.
    EMBED_MODEL: str = os.getenv("EMBED_MODEL", "text-embedding-nomic-embed-text-v1.5")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "qwen2.5-0.5b-instruct")

    # nomic-embed-text was trained with task prefixes. Using them noticeably
    # improves retrieval: documents get "search_document:", queries get
    # "search_query:". Turn off only if your embedding model doesn't use them.
    NOMIC_PREFIXES: bool = _bool("NOMIC_PREFIXES", True)

    # --- Qdrant -----------------------------------------------------------
    # You are running Qdrant in Docker, so the default points at it.
    # Leave QDRANT_URL blank to fall back to embedded Qdrant (no server).
    QDRANT_URL: str | None = os.getenv("QDRANT_URL", "http://localhost:6333") or None
    QDRANT_API_KEY: str | None = os.getenv("QDRANT_API_KEY") or None
    QDRANT_PATH: str = os.getenv(
        "QDRANT_PATH", str(Path(__file__).resolve().parent.parent / "qdrant_data")
    )
    COLLECTION: str = os.getenv("QDRANT_COLLECTION", "indian_law")

    # --- Bundled corpus ---------------------------------------------------
    # Shipped with the project so `python ingest_pdf.py` works with no args.
    DEFAULT_PDF: str = os.getenv(
        "DEFAULT_PDF",
        str(Path(__file__).resolve().parent / "data" / "constitution_of_india_2024.pdf"),
    )
    DEFAULT_TITLE: str = os.getenv("DEFAULT_TITLE", "Constitution of India (as on 1 May 2024)")

    # --- Retrieval / chunking / generation --------------------------------
    TOP_K: int = int(os.getenv("TOP_K", "4"))
    CHUNK_CHARS: int = int(os.getenv("CHUNK_CHARS", "900"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "700"))

    # --- Throughput budget: "not more than 50m should cross" --------------
    # A hard ceiling on how many tokens are allowed to CROSS into the LLM
    # (prompt + completion), summed across the whole process lifetime.
    # Once the budget is exhausted the engine stops calling the model and
    # falls back to the deterministic Python answer builder. Default: 50
    # million tokens. Set to 0 to disable the ceiling.
    MAX_CROSS_TOKENS: int = int(os.getenv("MAX_CROSS_TOKENS", "50000000"))
    # Per-request guard so a tiny model never chokes: the assembled context
    # (retrieved passages) sent in a single call is truncated to this many
    # characters before it "crosses" into the model.
    MAX_CONTEXT_CHARS: int = int(os.getenv("MAX_CONTEXT_CHARS", "6000"))

    # --- Agent: conversational memory ------------------------------------
    # How many prior (question, answer) turns to keep per session and feed
    # back in when resolving follow-up questions like "which article is that?"
    MEMORY_TURNS: int = int(os.getenv("MEMORY_TURNS", "6"))
    # Where per-session memory is persisted between restarts (JSON lines).
    MEMORY_PATH: str = os.getenv(
        "MEMORY_PATH", str(Path(__file__).resolve().parent.parent / "memory_store.json")
    )
    # Let the LLM rewrite follow-ups into standalone queries before retrieval.
    FOLLOWUP_REWRITE: bool = _bool("FOLLOWUP_REWRITE", True)

    # --- Skills ----------------------------------------------------------
    SKILLS_ENABLED: bool = _bool("SKILLS_ENABLED", True)

    # --- Voice -----------------------------------------------------------
    # Browser Web-Speech is used by default (no server cost, fully local).
    # These flags just tell the frontend what to switch on.
    VOICE_ENABLED: bool = _bool("VOICE_ENABLED", True)
    VOICE_TTS: bool = _bool("VOICE_TTS", True)   # speak answers
    VOICE_STT: bool = _bool("VOICE_STT", True)   # mic input

    # --- MCP server ------------------------------------------------------
    MCP_SERVER_NAME: str = os.getenv("MCP_SERVER_NAME", "habeas-indian-law")


settings = Settings()

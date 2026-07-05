"""Per-session conversation memory for the agent.

This is what lets the app "remember things": every question and its answer are
stored per session, so a later follow-up like "which article does that come
under?" can be resolved against what was said before. Memory is kept in RAM for
speed and mirrored to a small JSON file so it survives restarts.

Memory here is *conversational context* — it is deliberately NOT a second source
of truth for the law. Every legal answer is still produced by retrieving live
from the Qdrant vector database (see rag_engine / agent). Memory only supplies
the thread of the conversation so follow-ups can be understood.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from config import settings


@dataclass
class Turn:
    question: str
    answer: str
    # article numbers surfaced in that answer's sources, so a follow-up like
    # "which article is that?" has something concrete to hang on to.
    articles: list[str] = field(default_factory=list)
    ts: float = field(default_factory=time.time)


class ConversationMemory:
    """Thread-safe store of recent turns, keyed by session id."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, list[Turn]] = {}
        self._path = Path(settings.MEMORY_PATH)
        self._load()

    # -- persistence ------------------------------------------------------ #
    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            for sid, turns in raw.items():
                self._sessions[sid] = [Turn(**t) for t in turns]
        except Exception:  # noqa: BLE001 — corrupt file shouldn't crash boot
            self._sessions = {}

    def _save(self) -> None:
        try:
            data = {
                sid: [asdict(t) for t in turns]
                for sid, turns in self._sessions.items()
            }
            self._path.write_text(json.dumps(data), encoding="utf-8")
        except Exception:  # noqa: BLE001 — persistence is best-effort
            pass

    # -- api -------------------------------------------------------------- #
    def history(self, session_id: str) -> list[Turn]:
        with self._lock:
            return list(self._sessions.get(session_id, []))

    def last(self, session_id: str) -> Turn | None:
        h = self.history(session_id)
        return h[-1] if h else None

    def add(self, session_id: str, turn: Turn) -> None:
        with self._lock:
            turns = self._sessions.setdefault(session_id, [])
            turns.append(turn)
            # keep only the most recent MEMORY_TURNS turns
            if len(turns) > settings.MEMORY_TURNS:
                del turns[: -settings.MEMORY_TURNS]
            self._save()

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
            self._save()

    def as_transcript(self, session_id: str, max_turns: int | None = None) -> str:
        """Render recent turns as plain text for prompting the rewrite step."""
        turns = self.history(session_id)
        if max_turns:
            turns = turns[-max_turns:]
        lines: list[str] = []
        for t in turns:
            lines.append(f"User: {t.question}")
            # keep the assistant line short — we only need the gist for context
            ans = t.answer.strip().replace("\n", " ")
            if len(ans) > 300:
                ans = ans[:300] + "…"
            lines.append(f"Assistant: {ans}")
        return "\n".join(lines)


# a single shared instance used across the app
memory = ConversationMemory()

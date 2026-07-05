"""The agent: memory + skills + follow-up resolution, all grounded in RAG.

Flow for every turn:

    question ─▶ [memory] is this a follow-up? ─▶ rewrite to standalone query
                                                        │
                                                        ▼
                              [skills] route to the right capability
                                                        │
                                                        ▼
                     [RAG] embed → Qdrant retrieve → LLM generate (budgeted)
                                                        │
                                                        ▼
                              answer  ─▶ [memory] remember this turn

So "remembering" (memory) and "which article is that?" (follow-up rewrite) are
handled *before* retrieval, but the answer itself is always produced by the
vector-DB RAG pipeline — nothing is answered from memory alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import skills as skills_mod
from config import settings
from memory import Turn, memory
from rag_engine import Answer, RagEngine


@dataclass
class AgentResult:
    answer: Answer
    skill: str
    rewritten_query: str
    used_followup: bool


class Agent:
    def __init__(self, engine: RagEngine) -> None:
        self.engine = engine

    def handle(self, session_id: str, question: str, top_k: int | None = None) -> AgentResult:
        original = question.strip()
        query = original
        used_followup = False

        # 1) Follow-up resolution using memory ------------------------------
        if (
            settings.FOLLOWUP_REWRITE
            and memory.last(session_id) is not None
            and self.engine.looks_like_followup(original)
        ):
            transcript = memory.as_transcript(session_id, max_turns=settings.MEMORY_TURNS)
            rewritten = self.engine.rewrite_followup(original, transcript)
            if rewritten and rewritten.strip().lower() != original.lower():
                query = rewritten
                used_followup = True

        # 2) Skill routing --------------------------------------------------
        if settings.SKILLS_ENABLED:
            skill = skills_mod.route(query)
        else:
            skill = skills_mod.SKILLS["general_qa"]

        # 3) Run the skill (which runs the RAG pipeline) --------------------
        if skill.name == "general_qa" and top_k is not None:
            answer = self.engine.answer(query, top_k)
        else:
            answer = skill.run(self.engine, query)

        # 4) Remember this turn --------------------------------------------
        articles: list[str] = []
        for s in answer.sources:
            for a in self.engine._extract_article_numbers(s.text):
                if a not in articles:
                    articles.append(a)
        memory.add(session_id, Turn(question=original, answer=answer.answer, articles=articles))

        return AgentResult(
            answer=answer,
            skill=skill.name,
            rewritten_query=query,
            used_followup=used_followup,
        )

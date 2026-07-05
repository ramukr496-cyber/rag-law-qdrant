"""Skills: named capabilities the agent can choose between.

A "skill" is a small, self-describing unit of behaviour. The agent looks at the
(rewritten, standalone) question, picks the best-matching skill, and runs it.
Crucially, **every skill answers by going through the RAG pipeline** — it embeds
a query, retrieves live from the Qdrant vector database, and grounds its answer
in those passages. Skills change *how* the question is framed and *what* is
emphasised, not where the facts come from.

Skills are also what the MCP server exposes as tools, so the same capability is
available to the chat UI, to follow-up handling, and to external MCP clients.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, TYPE_CHECKING

if TYPE_CHECKING:  # avoid a circular import at runtime
    from rag_engine import Answer, RagEngine


@dataclass
class Skill:
    name: str
    description: str
    # (engine, query) -> Answer
    run: Callable[["RagEngine", str], "Answer"]
    # cheap keyword hints used by the router before falling back to the LLM
    triggers: tuple[str, ...] = ()


# --------------------------------------------------------------------------- #
# Skill implementations
# --------------------------------------------------------------------------- #
def _skill_general_qa(engine: "RagEngine", query: str) -> "Answer":
    """Default: straight retrieval-augmented answer over the corpus."""
    return engine.answer(query)


def _skill_classify_article(engine: "RagEngine", query: str) -> "Answer":
    """"Which article does X come under?" — retrieve, then lead with the
    article number(s) found in the most relevant passages."""
    from rag_engine import Answer  # local import to dodge circularity

    # strip the framing so retrieval focuses on the subject matter
    subject = re.sub(
        r"\b(which|what)\s+article[s]?\b|\bcome[s]?\s+under\b|\bfall[s]?\s+under\b"
        r"|\bunder\s+which\b|\bis\s+this\b|\bthe\s+above\b",
        " ",
        query,
        flags=re.IGNORECASE,
    ).strip() or query

    sources = engine.retrieve(subject)
    if not sources:
        return Answer(answer="Nothing in the vector database matched that yet.",
                      sources=[], generated=False)

    articles: list[str] = []
    for s in sources:
        for a in engine._extract_article_numbers(s.text):  # reuse engine logic
            if a not in articles:
                articles.append(a)

    if articles:
        arts = ", ".join(f"Article {a}" for a in articles[:5])
        lead = (
            f"Based on the retrieved passages, that appears to fall under {arts} "
            f"of the Constitution of India. "
        )
    else:
        lead = (
            "The retrieved passages don't state an explicit article number for "
            "that, but here is the most relevant text. "
        )

    # still hand the passages to the LLM for a grounded explanation
    body = engine._generate(query, sources)
    combined = lead + body
    return Answer(answer=combined, sources=sources, generated=True)


def _skill_article_lookup(engine: "RagEngine", query: str) -> "Answer":
    """"What does Article 21 say/protect?" — bias retrieval to that article."""
    return engine.answer(query)  # engine.retrieve already does hybrid article match


def _skill_define_term(engine: "RagEngine", query: str) -> "Answer":
    """Define/explain a legal term using the corpus."""
    return engine.answer(query)


# --------------------------------------------------------------------------- #
# Registry + router
# --------------------------------------------------------------------------- #
SKILLS: dict[str, Skill] = {
    "classify_article": Skill(
        name="classify_article",
        description="Identify which constitutional article/section a topic or a "
        "previously-discussed matter falls under.",
        run=_skill_classify_article,
        triggers=("which article", "what article", "come under", "fall under",
                  "under which", "which section"),
    ),
    "article_lookup": Skill(
        name="article_lookup",
        description="Explain what a specific numbered Article or Section says or "
        "protects (e.g. 'What does Article 21 protect?').",
        run=_skill_article_lookup,
        triggers=("article ", "section "),
    ),
    "define_term": Skill(
        name="define_term",
        description="Define or explain a legal term or concept from the corpus.",
        run=_skill_define_term,
        triggers=("what is", "define", "meaning of", "what does", "explain"),
    ),
    "general_qa": Skill(
        name="general_qa",
        description="General question answering grounded in the legal corpus. "
        "The default when no more specific skill fits.",
        run=_skill_general_qa,
        triggers=(),
    ),
}


def route(query: str) -> Skill:
    """Pick a skill by keyword hints; default to general_qa.

    Order matters: 'classify_article' is checked before 'article_lookup' so
    "which article does free speech come under" isn't mistaken for a lookup.
    """
    q = query.lower()
    for name in ("classify_article", "article_lookup", "define_term"):
        skill = SKILLS[name]
        if any(t in q for t in skill.triggers):
            # for article_lookup, require an actual number to be present
            if name == "article_lookup" and not re.search(r"\b(article|section)\s+\d", q):
                continue
            return skill
    return SKILLS["general_qa"]


def describe_skills() -> list[dict]:
    """Machine-readable skill list (used by /api/skills and the MCP server)."""
    return [{"name": s.name, "description": s.description} for s in SKILLS.values()]

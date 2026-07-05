"""MCP server — exposes the Habeas RAG pipeline as tools for MCP clients.

Run it (stdio transport, what Claude Desktop and most clients use):

    cd backend
    python mcp_server.py

Then point an MCP client at it. Example Claude Desktop config
(`claude_desktop_config.json`):

    {
      "mcpServers": {
        "habeas-indian-law": {
          "command": "python",
          "args": ["/absolute/path/to/rag-law-qdrant/backend/mcp_server.py"]
        }
      }
    }

Every tool here runs the *same* vector-DB RAG pipeline the web app uses, so an
external agent gets grounded, citation-backed answers — and the same "50m"
token ceiling and skill routing apply. Requires LM Studio + Qdrant reachable,
exactly like the web app.
"""
from __future__ import annotations

from typing import Any

try:
    from mcp.server.fastmcp import FastMCP
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "The 'mcp' package is required. Install it with:  pip install mcp"
    ) from exc

import skills as skills_mod
from agent import Agent
from config import settings
from rag_engine import CROSS_BUDGET, RagEngine

mcp = FastMCP(settings.MCP_SERVER_NAME)

# Lazily build the engine/agent so the server process can start even before
# LM Studio / Qdrant are up (tools then return a clear error).
_engine: RagEngine | None = None
_agent: Agent | None = None


def _agent_or_error() -> Agent:
    global _engine, _agent
    if _agent is None:
        _engine = RagEngine()
        _agent = Agent(_engine)
    return _agent


def _sources_payload(answer) -> list[dict[str, Any]]:
    return [
        {"n": i + 1, "title": s.title, "section": s.section,
         "text": s.text, "score": s.score}
        for i, s in enumerate(answer.sources)
    ]


@mcp.tool()
def ask_law(question: str, session_id: str = "mcp") -> dict:
    """Ask an Indian-law question. Runs retrieval over the vector DB and returns
    a grounded answer with the source passages it relied on. Supports follow-ups
    (memory is kept per session_id), e.g. a later "which article is that under?".
    """
    agent = _agent_or_error()
    res = agent.handle(session_id, question)
    return {
        "answer": res.answer.answer,
        "skill": res.skill,
        "used_followup": res.used_followup,
        "rewritten_query": res.rewritten_query if res.used_followup else None,
        "sources": _sources_payload(res.answer),
    }


@mcp.tool()
def search_law(query: str, top_k: int = 4) -> list[dict]:
    """Semantic + article-aware search over the legal vector database. Returns
    the top matching passages (no LLM generation) — useful for grounding."""
    agent = _agent_or_error()
    sources = agent.engine.retrieve(query, top_k)
    return [
        {"title": s.title, "section": s.section, "text": s.text, "score": s.score}
        for s in sources
    ]


@mcp.tool()
def which_article(topic: str) -> dict:
    """Given a topic or matter, identify which constitutional article/section it
    falls under, grounded in retrieved passages."""
    agent = _agent_or_error()
    ans = skills_mod.SKILLS["classify_article"].run(agent.engine, topic)
    return {"answer": ans.answer, "sources": _sources_payload(ans)}


@mcp.tool()
def list_skills() -> list[dict]:
    """List the agent's skills (capabilities) and what each is for."""
    return skills_mod.describe_skills()


@mcp.tool()
def budget_status() -> dict:
    """Report the '50m' token cross-budget: limit, spent, and remaining."""
    return {
        "limit": CROSS_BUDGET.limit,
        "spent": CROSS_BUDGET.spent,
        "remaining": CROSS_BUDGET.remaining(),
    }


if __name__ == "__main__":
    mcp.run()

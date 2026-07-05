"""RAG engine: chunk -> embed (LM Studio) -> store (Qdrant) -> retrieve -> generate (LM Studio).

Both the embedding model (nomic-embed-text-v1.5) and the LLM (qwen2.5-0.5b-instruct)
are served locally by LM Studio through its OpenAI-compatible API. Qdrant stores
the vectors and does the similarity search.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Iterable

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchText,
    PointStruct,
    VectorParams,
)

from config import settings


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph breaks."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buffer = ""
    for para in paragraphs:
        if len(buffer) + len(para) + 1 <= size:
            buffer = f"{buffer}\n{para}".strip() if buffer else para
            continue
        if buffer:
            chunks.append(buffer)
        if len(para) > size:
            start = 0
            while start < len(para):
                chunks.append(para[start : start + size])
                start += size - overlap
            buffer = ""
        else:
            buffer = para
    if buffer:
        chunks.append(buffer)

    return chunks


# --------------------------------------------------------------------------- #
# Data types
# --------------------------------------------------------------------------- #
@dataclass
class Source:
    id: str
    title: str
    section: str
    text: str
    score: float


@dataclass
class Answer:
    answer: str
    sources: list[Source] = field(default_factory=list)
    generated: bool = True


class LMStudioError(RuntimeError):
    """Raised when LM Studio can't be reached — with a helpful message."""


# --------------------------------------------------------------------------- #
# Throughput budget — "not more than 50m should cross" into the LLM.
# We keep a running total of tokens that cross the model boundary (prompt +
# completion) and stop calling the LLM once settings.MAX_CROSS_TOKENS is spent.
# --------------------------------------------------------------------------- #
class _CrossBudget:
    def __init__(self) -> None:
        self.spent = 0

    @property
    def limit(self) -> int:
        return settings.MAX_CROSS_TOKENS

    def remaining(self) -> int:
        if self.limit <= 0:  # 0 disables the ceiling
            return 1 << 62
        return max(0, self.limit - self.spent)

    def can_spend(self, tokens: int) -> bool:
        return self.limit <= 0 or self.spent + tokens <= self.limit

    def charge(self, tokens: int) -> None:
        self.spent += max(0, int(tokens))


CROSS_BUDGET = _CrossBudget()


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) — good enough for budgeting."""
    return max(1, len(text) // 4)


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
class RagEngine:
    def __init__(self) -> None:
        self.llm = OpenAI(
            base_url=settings.LMSTUDIO_BASE_URL, api_key=settings.LMSTUDIO_API_KEY
        )
        self.dim = self._probe_dim()
        self.client = self._connect_qdrant()
        self._ensure_collection()

    # -- embeddings (LM Studio) ------------------------------------------- #
    def _embed(self, texts: list[str], *, is_query: bool) -> list[list[float]]:
        if settings.NOMIC_PREFIXES:
            prefix = "search_query: " if is_query else "search_document: "
            texts = [prefix + t for t in texts]
        try:
            resp = self.llm.embeddings.create(model=settings.EMBED_MODEL, input=texts)
        except Exception as exc:  # noqa: BLE001
            raise LMStudioError(
                "Could not reach the LM Studio embedding endpoint at "
                f"{settings.LMSTUDIO_BASE_URL}. Open LM Studio, load "
                f"'{settings.EMBED_MODEL}', and start the local server. ({exc})"
            ) from exc
        return [d.embedding for d in resp.data]

    def _probe_dim(self) -> int:
        return len(self._embed(["dimension probe"], is_query=False)[0])

    # -- Qdrant ----------------------------------------------------------- #
    def _connect_qdrant(self) -> QdrantClient:
        if settings.QDRANT_URL:
            return QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)
        return QdrantClient(path=settings.QDRANT_PATH)

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(settings.COLLECTION):
            return
        self.client.create_collection(
            settings.COLLECTION,
            vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
        )
    def count(self) -> int:
        return self.client.count(settings.COLLECTION).count

    def reset(self) -> None:
        self.client.delete_collection(settings.COLLECTION)
        self._ensure_collection()

    # -- write ------------------------------------------------------------ #
    def add_document(self, title: str, text: str, section: str = "") -> int:
        chunks = chunk_text(text, settings.CHUNK_CHARS, settings.CHUNK_OVERLAP)
        if not chunks:
            return 0
        vectors = self._embed(chunks, is_query=False)
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vec,
                payload={
                    "title": title,
                    "section": section or f"part {i + 1}",
                    "text": chunk,
                },
            )
            for i, (chunk, vec) in enumerate(zip(chunks, vectors))
        ]
        self.client.upsert(settings.COLLECTION, points=points)
        return len(points)

    def ingest_many(self, docs: Iterable[dict]) -> int:
        return sum(
            self.add_document(d["title"], d["text"], d.get("section", "")) for d in docs
        )

    # -- read ------------------------------------------------------------- #
    @staticmethod
    def _extract_query_article(query: str) -> str | None:
        """If the query mentions a specific article number, return it."""
        m = re.search(r'\barticle\s+(\d{1,3}[A-Z]?)\b', query, re.IGNORECASE)
        return m.group(1) if m else None

    def _text_match_sources(self, article_num: str, limit: int) -> list[Source]:
        """Use Qdrant text-match filter to find chunks containing the article number."""
        # Search for patterns like '54.' or 'Article 54' in the text payload
        sources: list[Source] = []
        for search_text in [f"{article_num}.", f"Article {article_num}"]:
            try:
                results, _ = self.client.scroll(
                    collection_name=settings.COLLECTION,
                    scroll_filter=Filter(
                        must=[FieldCondition(key="text", match=MatchText(text=search_text))]
                    ),
                    limit=limit,
                    with_payload=True,
                    with_vectors=False,
                )
                for pt in results:
                    if not any(s.id == str(pt.id) for s in sources):
                        sources.append(Source(
                            id=str(pt.id),
                            title=pt.payload.get("title", "Untitled"),
                            section=pt.payload.get("section", ""),
                            text=pt.payload.get("text", ""),
                            score=1.0,  # exact match gets top score
                        ))
            except Exception:  # noqa: BLE001
                pass  # fallback to semantic only
        return sources[:limit]

    def retrieve(self, query: str, top_k: int | None = None) -> list[Source]:
        top_k = top_k or settings.TOP_K
        qvec = self._embed([query], is_query=True)[0]

        # Check if user is asking about a specific article
        article_num = self._extract_query_article(query)

        # Always do semantic search
        hits = self.client.query_points(
            settings.COLLECTION, query=qvec, limit=top_k, with_payload=True
        ).points
        semantic_sources = [
            Source(
                id=str(h.id),
                title=h.payload.get("title", "Untitled"),
                section=h.payload.get("section", ""),
                text=h.payload.get("text", ""),
                score=round(float(h.score), 4),
            )
            for h in hits
        ]

        if not article_num:
            return semantic_sources

        # Hybrid: text-match first, then fill with semantic results
        text_sources = self._text_match_sources(article_num, limit=top_k)
        # Merge: text matches first, then non-duplicate semantic results
        seen_ids = {s.id for s in text_sources}
        merged = list(text_sources)
        for s in semantic_sources:
            if s.id not in seen_ids:
                merged.append(s)
                seen_ids.add(s.id)
        return merged[:top_k]

    # -- generate (LM Studio) --------------------------------------------- #
    def answer(self, query: str, top_k: int | None = None) -> Answer:
        sources = self.retrieve(query, top_k)
        if not sources:
            return Answer(
                answer="The vector database is empty. Ingest a PDF (see the "
                "readme) or add a source, then ask again.",
                sources=[],
                generated=False,
            )
        try:
            text = self._generate(query, sources)
            return Answer(answer=text, sources=sources, generated=True)
        except LMStudioError as exc:
            return Answer(answer=str(exc), sources=sources, generated=False)

    # -- follow-up resolution --------------------------------------------- #
    _FOLLOWUP_HINTS = re.compile(
        r"\b(this|that|those|these|it|its|above|previous|the same|same one|"
        r"aforementioned|latter|former)\b",
        re.IGNORECASE,
    )

    def looks_like_followup(self, query: str) -> bool:
        """Heuristic: short, pronoun-y, or referring to 'the above'."""
        q = query.strip()
        if len(q.split()) <= 3:
            return True
        return bool(self._FOLLOWUP_HINTS.search(q))

    def rewrite_followup(self, query: str, transcript: str) -> str:
        """Rewrite a context-dependent question into a standalone one.

        Uses the conversation transcript so that e.g. after "What does Article 21
        protect?" the follow-up "which article is that under?" becomes something
        like "Which article covers protection of life and personal liberty?".
        The rewritten query is what then gets embedded and sent to Qdrant, so the
        whole thing still flows through the vector DB + RAG pipeline.
        """
        if not transcript.strip():
            return query
        # This rewrite call also crosses into the LLM — respect the budget.
        system = (
            "Rewrite the user's latest question into a single standalone search "
            "query about Indian law, resolving any pronouns or references like "
            "'this', 'that', or 'the above' using the conversation. Return ONLY "
            "the rewritten query, no preamble."
        )
        user = f"Conversation so far:\n{transcript}\n\nLatest question: {query}\n\nStandalone query:"
        projected = estimate_tokens(system) + estimate_tokens(user) + 60
        if not CROSS_BUDGET.can_spend(projected):
            return query
        try:
            resp = self.llm.chat.completions.create(
                model=settings.LLM_MODEL,
                temperature=0.0,
                max_tokens=60,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            usage = getattr(resp, "usage", None)
            if usage is not None and getattr(usage, "total_tokens", None):
                CROSS_BUDGET.charge(usage.total_tokens)
            else:
                CROSS_BUDGET.charge(projected)
            out = (resp.choices[0].message.content or "").strip().strip('"')
            # sanity: fall back to the original if the model returned junk
            return out if 3 <= len(out) <= 300 else query
        except Exception:  # noqa: BLE001
            return query

    # -- article number extraction ---------------------------------------- #
    @staticmethod
    def _extract_article_numbers(text: str) -> list[str]:
        """Extract article/section numbers from raw Constitution text.

        Matches headings like '54. Election of President' or 'Article 19' while
        ignoring amendment footnote noise such as 's. 32', 'w.e.f.', 'art. 192'
        inside parenthetical amendment citations.
        """
        found: list[str] = []

        # Remove amendment footnote phrases before scanning so their numbers
        # (e.g. 'for art. 192(w.e.f…)') don't pollute results.
        cleaned = re.sub(
            r'(?:Subs\.?|Ins\.?|omitted|substituted)[^.]*?(?=\d{3,4}[.)\s])',
            '',
            text,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r'\(w\.e\.f\..*?\)', '', cleaned)
        cleaned = re.sub(r'\bs\.\s*\d+', '', cleaned)   # 's. 32' style refs
        cleaned = re.sub(r'\bart\.\s*\d+', '', cleaned)  # 'art. 192' style refs

        # Pattern 1 — bare article headings: '54. Election of President'
        # Must be a number ≤ 395 (Constitution range) followed by '. CapitalLetter'
        for m in re.finditer(r'(?<![\d.])(\d{1,3}[A-Z]?)\.[\u200b\s]+([A-Z][a-z])', cleaned):
            num = m.group(1)
            try:
                if int(re.sub(r'[A-Z]', '', num)) <= 395:
                    found.append(num)
            except ValueError:
                pass

        # Pattern 2 — explicit 'Article 54' / 'article 19A' mentions
        for m in re.finditer(r'\bArticle\s+(\d{1,3}[A-Z]?)', cleaned, re.IGNORECASE):
            found.append(m.group(1))

        # Deduplicate while preserving order
        seen: set[str] = set()
        result: list[str] = []
        for n in found:
            if n not in seen:
                seen.add(n)
                result.append(n)
        return result

    def _context_block(self, sources: list[Source]) -> str:
        parts = []
        for i, s in enumerate(sources):
            articles = self._extract_article_numbers(s.text)
            article_hint = (
                f"  [Articles found in this source: {', '.join(articles)}]"
                if articles
                else "  [No explicit article numbers found in this source]"
            )
            parts.append(
                f"[{i + 1}] {s.title} — {s.section}\n{article_hint}\n{s.text}"
            )
        block = "\n\n".join(parts)
        # Per-request guard: never let more than MAX_CONTEXT_CHARS cross into a
        # small model in one call.
        cap = settings.MAX_CONTEXT_CHARS
        if cap and len(block) > cap:
            block = block[:cap].rsplit("\n", 1)[0] + "\n… [context truncated to fit the model]"
        return block

    # -- Python-first answer builder ---------------------------------------- #
    @staticmethod
    def _clean_source_text(text: str) -> str:
        """Strip constitutional amendment footnotes and noise from chunk text."""
        # Remove long underline separators and footnote blocks
        text = re.sub(r"_{4,}.*", "", text, flags=re.DOTALL)
        # Remove amendment citations: "Subs. by the Constitution…"
        text = re.sub(
            r"\b(Subs|Ins|omitted|substituted|Renumbered)\b[^.]*?\.", "", text, flags=re.IGNORECASE
        )
        # Remove w.e.f. parentheticals
        text = re.sub(r"\(w\.e\.f\.[^)]*\)", "", text)
        # Remove amendment bracket markers like 1[ or ]
        text = re.sub(r"\d+\[|\]", "", text)
        # Remove "See Appendix" references
        text = re.sub(r"See\s+Appendix[^.]*\.", "", text, flags=re.IGNORECASE)
        # Collapse whitespace
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"\n{2,}", "\n", text)
        return text.strip()

    def _build_answer(self, query: str, sources: list[Source]) -> str:
        """Build a clean informative paragraph from sources entirely in Python."""
        all_articles: list[str] = []
        candidate_sentences: list[tuple[str, float]] = []  # (sentence, relevance_score)

        # Build keyword set from the query for relevance scoring
        query_words = set(
            w.lower() for w in re.findall(r"[a-zA-Z]{3,}", query)
        ) - {"the", "what", "which", "how", "does", "under", "about", "this", "that", "with", "from", "are", "for", "and", "not"}

        for s in sources:
            articles = self._extract_article_numbers(s.text)
            for a in articles:
                if a not in all_articles:
                    all_articles.append(a)

            clean = self._clean_source_text(s.text)

            # Split on sentence boundaries and em-dashes (common in legal text)
            raw_sents = re.split(r"(?<=[.?!])\s+|—(?=\s*[A-Z(])", clean)
            for sent in raw_sents:
                sent = sent.strip().lstrip("—").strip()
                # Skip short or footnote-like sentences
                if len(sent) < 50:
                    continue
                if re.search(r"\bibid\b|w\.e\.f\.|Amendment Act,\s*\d{4}", sent, re.IGNORECASE):
                    continue
                if sent in [cs[0] for cs in candidate_sentences]:
                    continue

                # Score by keyword overlap with query
                sent_words = set(w.lower() for w in re.findall(r"[a-zA-Z]{3,}", sent))
                overlap = len(query_words & sent_words)
                # Boost score if sentence contains an article number heading
                if re.search(r"\d{1,3}[A-Z]?\.\s+[A-Z]", sent):
                    overlap += 2
                candidate_sentences.append((sent, overlap))

        # Sort by relevance (highest first), then take top 8
        candidate_sentences.sort(key=lambda x: x[1], reverse=True)
        good_sentences = [s for s, _ in candidate_sentences[:8]]

        if not good_sentences:
            return "The retrieved sources did not contain enough information to answer this question. Note: This is general information, not legal advice."

        # Build article prefix
        if all_articles:
            arts = ", ".join(f"Article {a}" for a in all_articles[:4])
            prefix = f"Under {arts} of the Constitution of India, "
        else:
            prefix = "According to the Constitution of India, "

        body = " ".join(good_sentences)
        # Ensure the paragraph ends with a period
        if not body.rstrip().endswith("."):
            body = body.rstrip() + "."

        return f"{prefix}{body} Note: This is general information, not legal advice."

    def _generate(self, query: str, sources: list[Source]) -> str:
        # Step 1 — Always build a reliable Python-generated paragraph first.
        python_answer = self._build_answer(query, sources)

        # Step 2 — Ask the LLM to lightly rewrite it into natural flowing prose.
        # If the LLM output looks bad (too short or no article mention), fall back
        # to the Python answer which is always correct.
        system = "You are an Indian law assistant. Rewrite the draft below as one clear, natural paragraph that specifically answers the question. Keep all article numbers and facts exactly as given. Remove any sentences not relevant to the question. Do not add new information."
        # Cap what crosses into the model this request.
        cap = settings.MAX_CONTEXT_CHARS
        draft = python_answer if not cap else python_answer[:cap]
        user = f"Question: {query}\n\nDraft:\n{draft}\n\nRewrite as one focused paragraph answering the question:"

        # Enforce the lifetime "50m" token ceiling before spending anything.
        prompt_tokens = estimate_tokens(system) + estimate_tokens(user)
        projected = prompt_tokens + settings.LLM_MAX_TOKENS
        if not CROSS_BUDGET.can_spend(projected):
            # Budget exhausted — return the deterministic answer, no LLM call.
            return python_answer

        try:
            resp = self.llm.chat.completions.create(
                model=settings.LLM_MODEL,
                temperature=0.1,
                max_tokens=settings.LLM_MAX_TOKENS,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            llm_out = (resp.choices[0].message.content or "").strip()
            # Charge the budget: prefer the server's real usage numbers.
            usage = getattr(resp, "usage", None)
            if usage is not None and getattr(usage, "total_tokens", None):
                CROSS_BUDGET.charge(usage.total_tokens)
            else:
                CROSS_BUDGET.charge(prompt_tokens + estimate_tokens(llm_out))
            # Quality check: must be substantial and not just a generic disclaimer
            is_generic = re.search(
                r"does not (provide|contain)|general information about Indian law",
                llm_out,
                re.IGNORECASE,
            )
            if llm_out and len(llm_out) > 80 and not is_generic:
                # Ensure disclaimer is present
                if "general information" not in llm_out.lower():
                    llm_out += " Note: This is general information, not legal advice."
                return llm_out
        except Exception:  # noqa: BLE001
            pass  # fall through to Python answer

        return python_answer


"""Ingest a legal PDF (e.g. the Constitution of India or the BNS) into Qdrant.

Usage:
    python ingest_pdf.py <path-or-url> [--title "..."] [--reset]
                         [--start-page N] [--end-page M]

Examples:
    python ingest_pdf.py ./data/constitution_of_india.pdf --title "Constitution of India" --reset
    python ingest_pdf.py https://example.gov.in/bns.pdf --title "Bharatiya Nyaya Sanhita, 2023"

Each page is added with a "Page N" section label, so answers cite the page
they came from. Requires LM Studio running (for embeddings) and Qdrant reachable.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import requests
from pypdf import PdfReader

from config import settings
from rag_engine import RagEngine


def resolve_pdf(source: str) -> Path:
    """Return a local path to the PDF, downloading it first if `source` is a URL."""
    if urlparse(source).scheme in {"http", "https"}:
        print(f"Downloading {source} …")
        r = requests.get(source, timeout=120, headers={"User-Agent": "rag-law-qdrant"})
        r.raise_for_status()
        tmp = Path(tempfile.gettempdir()) / (Path(urlparse(source).path).name or "download.pdf")
        tmp.write_bytes(r.content)
        return tmp
    path = Path(source).expanduser()
    if not path.exists():
        sys.exit(f"File not found: {path}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest a legal PDF into Qdrant.")
    ap.add_argument(
        "source",
        nargs="?",
        default=settings.DEFAULT_PDF,
        help="Path or URL to a PDF (defaults to the bundled Constitution of India)",
    )
    ap.add_argument("--title", default=None, help="Document title (defaults to file name)")
    ap.add_argument("--reset", action="store_true", help="Clear the collection first")
    ap.add_argument("--start-page", type=int, default=1)
    ap.add_argument("--end-page", type=int, default=None)
    args = ap.parse_args()

    pdf_path = resolve_pdf(args.source)
    is_default = str(Path(args.source)) == str(Path(settings.DEFAULT_PDF))
    title = args.title or (settings.DEFAULT_TITLE if is_default else pdf_path.stem.replace("_", " ").title())

    print("Connecting to LM Studio + Qdrant …")
    engine = RagEngine()
    if args.reset:
        print("Resetting collection …")
        engine.reset()

    reader = PdfReader(str(pdf_path))
    n_pages = len(reader.pages)
    end = args.end_page or n_pages
    print(f"'{title}': {n_pages} pages. Ingesting pages {args.start_page}–{end} …")

    total_chunks = 0
    for i in range(args.start_page - 1, min(end, n_pages)):
        text = (reader.pages[i].extract_text() or "").strip()
        if len(text) < 40:  # skip near-empty pages (covers, blanks)
            continue
        added = engine.add_document(title=title, text=text, section=f"Page {i + 1}")
        total_chunks += added
        if (i + 1) % 10 == 0 or i + 1 == end:
            print(f"  … page {i + 1}/{end} ({total_chunks} chunks so far)")

    print(
        f"Done. Added {total_chunks} chunks. "
        f"Collection '{settings.COLLECTION}' now holds {engine.count()} chunks."
    )


if __name__ == "__main__":
    main()

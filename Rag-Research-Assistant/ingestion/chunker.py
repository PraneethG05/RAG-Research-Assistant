"""
Turns section-labeled text into overlapping word-count-bounded chunks,
each tagged with the metadata needed for citation-grounded answers:
paper_id, title, section, and starting page.

Chunking within sections (rather than across the whole raw PDF text) keeps
each chunk topically coherent, which is what makes "only show me the
Methods section" filtering and per-section retrieval possible later.
"""
from __future__ import annotations

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def _split_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text] if words else []
    chunks = []
    start = 0
    step = max(size - overlap, 1)
    while start < len(words):
        chunk_words = words[start:start + size]
        chunks.append(" ".join(chunk_words))
        if start + size >= len(words):
            break
        start += step
    return chunks


def chunk_paper(paper_meta: dict, sections: list[dict]) -> list[dict]:
    """
    paper_meta: record from arxiv_fetcher (has arxiv_id, title, ...)
    sections:   output of pdf_parser.extract_sections()

    Returns a flat list of chunk dicts ready to embed:
        {
          "id": "2005.11401_methods_0",
          "text": "...",
          "paper_id": "2005.11401",
          "title": "...",
          "section": "methods",
          "page_start": 4,
        }
    """
    chunks = []
    # A heading like "Method" can match several times in one paper, so the
    # counter runs across the whole paper per section name to keep IDs unique.
    section_counters: dict[str, int] = {}
    for sec in sections:
        pieces = _split_words(
            sec["text"], config.CHUNK_SIZE_WORDS, config.CHUNK_OVERLAP_WORDS
        )
        for piece in pieces:
            idx = section_counters.get(sec["section"], 0)
            section_counters[sec["section"]] = idx + 1
            chunk_id = f"{paper_meta['arxiv_id']}_{sec['section']}_{idx}"
            chunks.append({
                "id": chunk_id,
                "text": piece,
                "paper_id": paper_meta["arxiv_id"],
                "title": paper_meta["title"],
                "section": sec["section"],
                "page_start": sec["page_start"],
            })
    return chunks

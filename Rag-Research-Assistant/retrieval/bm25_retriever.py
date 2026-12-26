"""
BM25 sparse retrieval over the same chunk corpus stored in Chroma.

Why BM25 alongside dense embeddings: scientific papers are full of exact
terminology (model names like "BERT", dataset names like "SQuAD", acronyms)
that dense embedding models often blur together semantically. BM25's exact
term matching catches these cases dense search alone tends to miss.

The BM25 index is rebuilt in memory from the current chunk corpus each time
`build_index()` is called (cheap at personal-project scale - a few thousand
chunks). For a much larger corpus you'd persist and incrementally update it.
"""
from __future__ import annotations

import re
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from retrieval.vector_store import get_all_chunks_for_bm25

_bm25_index = None
_bm25_chunks = None


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def build_index():
    """Call this once after ingesting/updating papers, before searching."""
    global _bm25_index, _bm25_chunks
    from rank_bm25 import BM25Okapi

    _bm25_chunks = get_all_chunks_for_bm25()
    tokenized_corpus = [_tokenize(c["text"]) for c in _bm25_chunks]
    _bm25_index = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
    return len(_bm25_chunks)


def bm25_search(query: str, top_k: int) -> list[dict]:
    """Returns [{'id', 'text', 'metadata', 'score'}, ...] sorted best-first."""
    if _bm25_index is None:
        build_index()
    if _bm25_index is None or not _bm25_chunks:
        return []

    scores = _bm25_index.get_scores(_tokenize(query))
    ranked = sorted(
        range(len(scores)), key=lambda i: scores[i], reverse=True
    )[:top_k]

    hits = []
    for i in ranked:
        if scores[i] <= 0:
            continue
        chunk = _bm25_chunks[i]
        hits.append({
            "id": chunk["id"],
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "score": float(scores[i]),
        })
    return hits

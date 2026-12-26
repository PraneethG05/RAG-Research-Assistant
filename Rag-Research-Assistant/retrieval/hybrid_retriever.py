"""
Combines dense (embedding) and sparse (BM25) retrieval using Reciprocal
Rank Fusion (RRF) instead of naively averaging raw scores.

Why RRF: cosine similarity and BM25 scores live on completely different
scales, so combining them directly is apples-to-oranges. RRF instead uses
each method's *rank* (1st place, 2nd place, ...), which sidesteps scale
mismatches entirely and is the standard approach used in production hybrid
search systems (e.g. Elasticsearch's RRF, Azure AI Search).

    RRF_score(doc) = sum over each retriever of  1 / (k + rank_in_that_list)
"""
from __future__ import annotations

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from retrieval.vector_store import dense_search
from retrieval.bm25_retriever import bm25_search


def hybrid_search(query: str, where: dict | None = None) -> list[dict]:
    """Returns fused candidates sorted best-first, each with an 'rrf_score'
    plus the original dense/bm25 hit info for debugging/UI display."""
    dense_hits = dense_search(query, top_k=config.DENSE_TOP_K, where=where)
    sparse_hits = bm25_search(query, top_k=config.BM25_TOP_K)

    rrf_scores: dict[str, float] = {}
    chunk_lookup: dict[str, dict] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        rrf_scores[hit["id"]] = rrf_scores.get(hit["id"], 0.0) + 1.0 / (config.RRF_K + rank)
        chunk_lookup[hit["id"]] = hit

    for rank, hit in enumerate(sparse_hits, start=1):
        rrf_scores[hit["id"]] = rrf_scores.get(hit["id"], 0.0) + 1.0 / (config.RRF_K + rank)
        chunk_lookup.setdefault(hit["id"], hit)

    fused = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)

    results = []
    for chunk_id, score in fused:
        chunk = chunk_lookup[chunk_id]
        results.append({
            "id": chunk_id,
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "rrf_score": score,
        })
    return results

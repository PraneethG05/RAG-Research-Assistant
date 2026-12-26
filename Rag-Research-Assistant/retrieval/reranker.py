"""
Cross-encoder re-ranking of fused hybrid-search candidates.

Why rerank: bi-encoder embeddings (used for the fast initial dense search)
embed the query and each document independently, which is fast but loses
fine-grained interaction between query and document. A cross-encoder scores
the (query, document) pair jointly - much slower, so it's only run on the
small candidate set from hybrid search, not the whole corpus - and gives a
meaningfully more accurate relevance ranking.
"""
from __future__ import annotations

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(config.RERANKER_MODEL_NAME)
    return _reranker


def rerank(query: str, candidates: list[dict], top_k: int = None) -> list[dict]:
    """candidates: output of hybrid_retriever.hybrid_search().
    Returns the same dicts, trimmed to top_k, sorted by 'rerank_score' desc,
    with raw cross-encoder logits normalized to roughly [0, 1] via sigmoid."""
    if not candidates:
        return []
    top_k = top_k or config.RERANK_TOP_K
    model = get_reranker()

    pairs = [[query, c["text"]] for c in candidates[:config.RERANK_TOP_K * 2]]
    raw_scores = model.predict(pairs)

    import math
    for c, score in zip(candidates, raw_scores):
        c["rerank_score"] = 1 / (1 + math.exp(-float(score)))  # sigmoid

    reranked = sorted(candidates[:len(pairs)], key=lambda c: c["rerank_score"], reverse=True)
    return reranked[:top_k]

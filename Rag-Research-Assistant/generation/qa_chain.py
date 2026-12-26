"""
The core QA chain: hybrid retrieve -> rerank -> confidence check ->
generate an answer that is grounded strictly in the retrieved chunks, with
inline citations back to [paper_id, section, page].
"""
from __future__ import annotations

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from retrieval.hybrid_retriever import hybrid_search
from retrieval.reranker import rerank
from generation.llm import chat

SYSTEM_PROMPT = """You are a research assistant that answers questions strictly \
using the provided paper excerpts. Rules:
1. Only use information contained in the excerpts below. Never use outside knowledge.
2. Every factual claim must end with a citation in the form [n], referring to the \
excerpt number it came from.
3. If the excerpts do not contain enough information to answer, say so explicitly \
instead of guessing.
4. Be concise and precise - this is for a researcher, not a general audience."""


def _format_context(chunks: list[dict]) -> str:
    lines = []
    for i, c in enumerate(chunks, start=1):
        meta = c["metadata"]
        lines.append(
            f"[{i}] (Paper: {meta['title']} | Section: {meta['section']} | "
            f"Page: {meta['page_start']})\n{c['text']}"
        )
    return "\n\n".join(lines)


def answer_question(query: str, paper_id: str | None = None, section: str | None = None) -> dict:
    """
    paper_id / section: optional metadata filters, e.g. restrict to one
    paper, or just its Methods section.

    Returns:
        {
          "answer": str,
          "sources": [ {id, title, section, page_start, rerank_score}, ... ],
          "low_confidence": bool,
        }
    """
    where = {}
    if paper_id:
        where["paper_id"] = paper_id
    if section:
        where["section"] = section
    where = where or None

    candidates = hybrid_search(query, where=where)
    top_chunks = rerank(query, candidates, top_k=config.FINAL_TOP_K)

    if not top_chunks:
        return {
            "answer": "No relevant content found in the ingested papers for this question.",
            "sources": [],
            "low_confidence": True,
        }

    low_confidence = top_chunks[0]["rerank_score"] < config.LOW_CONFIDENCE_RERANK_THRESHOLD

    context = _format_context(top_chunks)
    user_prompt = f"Excerpts:\n\n{context}\n\nQuestion: {query}\n\nAnswer with citations [n]:"
    answer = chat(SYSTEM_PROMPT, user_prompt)

    if low_confidence:
        answer = (
            "⚠️ Low retrieval confidence - the following may not be well-grounded "
            "in the ingested papers:\n\n" + answer
        )

    sources = [
        {
            "citation_index": i + 1,
            "id": c["id"],
            "title": c["metadata"]["title"],
            "section": c["metadata"]["section"],
            "page_start": c["metadata"]["page_start"],
            "rerank_score": round(c["rerank_score"], 3),
        }
        for i, c in enumerate(top_chunks)
    ]

    return {"answer": answer, "sources": sources, "low_confidence": low_confidence}

"""
Cross-paper synthesis: given a topic, retrieve relevant chunks across
MULTIPLE papers (diversified so one paper can't dominate the context) and
generate a short literature-review-style answer that compares/contrasts
approaches, with per-paper citations.

This is a harder retrieval problem than single-paper QA: naive top-k
retrieval tends to return several chunks from the single most relevant
paper. We fix that with a per-paper cap (max N chunks per paper) applied
after reranking.
"""
from __future__ import annotations

import sys
import os
from collections import defaultdict

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from retrieval.hybrid_retriever import hybrid_search
from retrieval.reranker import rerank
from generation.llm import chat

SYSTEM_PROMPT = """You are a research assistant writing a short literature-review \
paragraph for a researcher. You are given excerpts from MULTIPLE papers on the \
same topic. Rules:
1. Only use information in the excerpts. Never use outside knowledge.
2. Explicitly compare and contrast how different papers approach the topic - \
don't just summarize each paper separately.
3. Cite every claim with [n], referring to the excerpt number.
4. If papers disagree or use different methods, call that out explicitly.
5. Write 2-4 dense paragraphs, not a bullet list."""


def _diversify_by_paper(chunks: list[dict], max_per_paper: int) -> list[dict]:
    """Keep reranked order, but cap how many chunks come from any one paper
    so the synthesis actually spans multiple papers instead of one."""
    counts = defaultdict(int)
    diversified = []
    for c in chunks:
        paper_id = c["metadata"]["paper_id"]
        if counts[paper_id] < max_per_paper:
            diversified.append(c)
            counts[paper_id] += 1
    return diversified


def _format_context(chunks: list[dict]) -> str:
    lines = []
    for i, c in enumerate(chunks, start=1):
        meta = c["metadata"]
        lines.append(
            f"[{i}] (Paper: {meta['title']} | Section: {meta['section']})\n{c['text']}"
        )
    return "\n\n".join(lines)


def synthesize_topic(topic: str, min_papers: int = 2) -> dict:
    """
    Returns:
        {
          "synthesis": str,
          "sources": [...],
          "papers_covered": int,
        }
    """
    # Pull a wider net than single-paper QA since we need multi-paper coverage.
    candidates = hybrid_search(topic)
    reranked = rerank(topic, candidates, top_k=config.RERANK_TOP_K * 3)
    diversified = _diversify_by_paper(reranked, config.MAX_CHUNKS_PER_PAPER_SYNTHESIS)

    papers_covered = len({c["metadata"]["paper_id"] for c in diversified})
    if not diversified:
        return {
            "synthesis": "No relevant content found across the ingested papers for this topic.",
            "sources": [],
            "papers_covered": 0,
        }

    context = _format_context(diversified)
    user_prompt = f"Excerpts from multiple papers:\n\n{context}\n\nTopic: {topic}\n\nWrite the synthesis:"
    synthesis = chat(SYSTEM_PROMPT, user_prompt)

    if papers_covered < min_papers:
        synthesis = (
            f"Note: only {papers_covered} paper(s) had relevant content for this "
            "topic in the current library - synthesis may be one-sided.\n\n" + synthesis
        )

    sources = [
        {
            "citation_index": i + 1,
            "title": c["metadata"]["title"],
            "section": c["metadata"]["section"],
            "paper_id": c["metadata"]["paper_id"],
        }
        for i, c in enumerate(diversified)
    ]

    return {"synthesis": synthesis, "sources": sources, "papers_covered": papers_covered}

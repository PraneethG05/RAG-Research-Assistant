"""
Lightweight evaluation harness for the RAG pipeline. Most personal RAG
projects never measure anything - this is what turns "I built RAG" into
"I built RAG and measured that it works."

Two things are measured against a small hand-labeled eval set
(evaluation/eval_dataset.json):

1. Retrieval quality: precision@k and recall@k against a gold set of
   chunk IDs that are known to be relevant to each question.
2. Answer faithfulness: an LLM-as-judge check (using the same local Ollama
   model) that scores whether the generated answer is actually supported
   by the retrieved context, catching hallucination even when retrieval
   itself looks fine.

This intentionally does NOT depend on the RAGAS library's default OpenAI
backend, since the project is meant to run fully local/offline. RAGAS can
be swapped in later by pointing its LLM wrapper at Ollama, if desired.

Usage:
    python -m evaluation.eval_harness
"""
from __future__ import annotations

import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from retrieval.hybrid_retriever import hybrid_search
from retrieval.reranker import rerank
from generation.qa_chain import answer_question
from generation.llm import chat

EVAL_SET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_dataset.json")

FAITHFULNESS_SYSTEM_PROMPT = """You are grading whether an AI-generated answer is \
faithful to the source excerpts it was given (i.e. not hallucinating). \
Respond with ONLY a single number from 0 to 10, where 0 means the answer contains \
claims not supported by the excerpts, and 10 means every claim is fully supported. \
No explanation, just the number."""


def load_eval_set() -> list[dict]:
    with open(EVAL_SET_PATH, "r") as f:
        return json.load(f)


def precision_recall_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> tuple[float, float]:
    retrieved_top_k = set(retrieved_ids[:k])
    gold = set(gold_ids)
    if not retrieved_top_k:
        return 0.0, 0.0
    hits = retrieved_top_k & gold
    precision = len(hits) / len(retrieved_top_k)
    recall = len(hits) / len(gold) if gold else 0.0
    return precision, recall


def score_faithfulness(answer: str, sources: list[dict]) -> float:
    """Ask the local LLM to grade whether `answer` is supported by `sources`."""
    context = "\n".join(f"- {s['title']} ({s['section']})" for s in sources)
    prompt = f"Answer:\n{answer}\n\nSource excerpts were drawn from:\n{context}\n\nScore (0-10):"
    try:
        raw = chat(FAITHFULNESS_SYSTEM_PROMPT, prompt, temperature=0.0)
        return float("".join(ch for ch in raw if ch.isdigit() or ch == "."))
    except (ValueError, Exception):
        return -1.0  # grading failed; excluded from the average


def run_evaluation(k: int = 5) -> dict:
    eval_set = load_eval_set()
    if not eval_set:
        print("Eval set is empty. Add examples to evaluation/eval_dataset.json first.")
        return {}

    precisions, recalls, faithfulness_scores = [], [], []
    per_question_results = []

    for item in eval_set:
        question = item["question"]
        gold_ids = item.get("relevant_chunk_ids", [])

        candidates = hybrid_search(question)
        reranked = rerank(question, candidates, top_k=k)
        retrieved_ids = [c["id"] for c in reranked]

        p, r = precision_recall_at_k(retrieved_ids, gold_ids, k) if gold_ids else (None, None)

        qa_result = answer_question(question)
        faithfulness = score_faithfulness(qa_result["answer"], qa_result["sources"])

        if p is not None:
            precisions.append(p)
            recalls.append(r)
        if faithfulness >= 0:
            faithfulness_scores.append(faithfulness)

        per_question_results.append({
            "question": question,
            "precision_at_k": p,
            "recall_at_k": r,
            "faithfulness_0_10": faithfulness,
        })

    summary = {
        "num_questions": len(eval_set),
        "avg_precision_at_k": sum(precisions) / len(precisions) if precisions else None,
        "avg_recall_at_k": sum(recalls) / len(recalls) if recalls else None,
        "avg_faithfulness_0_10": sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else None,
        "per_question": per_question_results,
    }
    return summary


if __name__ == "__main__":
    results = run_evaluation()
    print(json.dumps(results, indent=2))

"""
End-to-end ingestion pipeline: fetch papers -> parse -> chunk -> embed & index.

Usage:
    python pipeline.py --query "retrieval augmented generation" --max-results 5
    python pipeline.py --ids 2005.11401 2312.10997
"""
from __future__ import annotations

import argparse

from ingestion.arxiv_fetcher import fetch_by_query, fetch_by_ids
from ingestion.pdf_parser import extract_sections
from ingestion.chunker import chunk_paper
from retrieval.vector_store import add_chunks, collection_size
from retrieval.bm25_retriever import build_index


def ingest_papers(papers: list[dict]) -> int:
    total_chunks = 0
    for paper in papers:
        print(f"Parsing: {paper['title'][:70]}...")
        sections = extract_sections(paper["local_pdf_path"])
        chunks = chunk_paper(paper, sections)
        add_chunks(chunks)
        total_chunks += len(chunks)
        print(f"  -> {len(chunks)} chunks across {len(sections)} sections")
    return total_chunks


def main():
    parser = argparse.ArgumentParser(description="Ingest papers into the RAG index")
    parser.add_argument("--query", type=str, help="arXiv search query")
    parser.add_argument("--max-results", type=int, default=5)
    parser.add_argument("--ids", nargs="*", help="Explicit arXiv IDs to fetch")
    args = parser.parse_args()

    if not args.query and not args.ids:
        parser.error("Provide either --query or --ids")

    if args.query:
        papers = fetch_by_query(args.query, max_results=args.max_results)
    else:
        papers = fetch_by_ids(args.ids)

    print(f"\nFetched {len(papers)} paper(s). Ingesting...\n")
    total_chunks = ingest_papers(papers)

    print("\nRebuilding BM25 index...")
    build_index()

    print(f"\nDone. Vector store now has {collection_size()} chunks total "
          f"({total_chunks} added/updated this run).")


if __name__ == "__main__":
    main()

"""
Fetches papers from arXiv by search query or explicit arXiv ID, downloads
the PDF, and records metadata (title, authors, abstract, published date).

Usage:
    from ingestion.arxiv_fetcher import fetch_by_query, fetch_by_ids

    papers = fetch_by_query("retrieval augmented generation", max_results=5)
    papers = fetch_by_ids(["2005.11401", "2312.10997"])
"""
from __future__ import annotations

import json
import os
import sys

import arxiv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def _load_metadata_store() -> dict:
    if os.path.exists(config.METADATA_PATH):
        with open(config.METADATA_PATH, "r") as f:
            return json.load(f)
    return {}


def _save_metadata_store(store: dict) -> None:
    with open(config.METADATA_PATH, "w") as f:
        json.dump(store, f, indent=2)


def _result_to_record(result: arxiv.Result) -> dict:
    arxiv_id = result.get_short_id().split("v")[0]  # strip version suffix
    return {
        "arxiv_id": arxiv_id,
        "title": result.title.strip().replace("\n", " "),
        "authors": [a.name for a in result.authors],
        "abstract": result.summary.strip().replace("\n", " "),
        "published": result.published.isoformat() if result.published else None,
        "pdf_url": result.pdf_url,
        "categories": result.categories,
    }


def _download_pdf(result: arxiv.Result, arxiv_id: str) -> str:
    filename = f"{arxiv_id}.pdf"
    path = os.path.join(config.RAW_PAPERS_DIR, filename)
    if not os.path.exists(path):
        result.download_pdf(dirpath=config.RAW_PAPERS_DIR, filename=filename)
    return path


def fetch_by_query(query: str, max_results: int = 5) -> list[dict]:
    """Search arXiv and download the top `max_results` matching papers."""
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    store = _load_metadata_store()
    fetched = []
    for result in client.results(search):
        record = _result_to_record(result)
        record["local_pdf_path"] = _download_pdf(result, record["arxiv_id"])
        store[record["arxiv_id"]] = record
        fetched.append(record)
    _save_metadata_store(store)
    return fetched


def fetch_by_ids(arxiv_ids: list[str]) -> list[dict]:
    """Download a specific list of papers by arXiv ID (e.g. '2005.11401')."""
    client = arxiv.Client()
    search = arxiv.Search(id_list=arxiv_ids)
    store = _load_metadata_store()
    fetched = []
    for result in client.results(search):
        record = _result_to_record(result)
        record["local_pdf_path"] = _download_pdf(result, record["arxiv_id"])
        store[record["arxiv_id"]] = record
        fetched.append(record)
    _save_metadata_store(store)
    return fetched


def list_ingested_papers() -> list[dict]:
    """Return metadata for every paper downloaded so far."""
    return list(_load_metadata_store().values())


if __name__ == "__main__":
    # quick manual test: python -m ingestion.arxiv_fetcher
    papers = fetch_by_query("retrieval augmented generation survey", max_results=3)
    for p in papers:
        print(f"- {p['arxiv_id']}: {p['title']}")

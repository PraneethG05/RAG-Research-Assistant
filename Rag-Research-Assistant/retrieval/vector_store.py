"""
Thin wrapper around a persistent ChromaDB collection: add chunks, query by
embedding, with optional metadata filters (e.g. section, paper_id).
"""
from __future__ import annotations

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from retrieval.embeddings import embed_texts, embed_query

_client = None
_collection = None


def get_collection():
    global _client, _collection
    if _collection is None:
        import chromadb
        from chromadb.config import Settings
        _client = chromadb.PersistentClient(
            path=config.CHROMA_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        _collection = _client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def add_chunks(chunks: list[dict]) -> None:
    """chunks: list of dicts from ingestion.chunker.chunk_paper()."""
    if not chunks:
        return
    collection = get_collection()
    ids = [c["id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    metadatas = [
        {
            "paper_id": c["paper_id"],
            "title": c["title"],
            "section": c["section"],
            "page_start": c["page_start"],
        }
        for c in chunks
    ]
    embeddings = embed_texts(texts)
    # Chroma upserts on matching id, so re-ingesting a paper is safe/idempotent.
    collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)


def dense_search(query: str, top_k: int, where: dict | None = None) -> list[dict]:
    """Returns [{'id', 'text', 'metadata', 'score'}, ...] sorted best-first.
    `score` here is cosine similarity (higher = better)."""
    collection = get_collection()
    query_embedding = embed_query(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where,
    )
    hits = []
    if not results["ids"] or not results["ids"][0]:
        return hits
    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i]  # cosine distance (lower=better)
        hits.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "score": 1 - distance,  # convert to similarity
        })
    return hits


def collection_size() -> int:
    return get_collection().count()


def get_all_chunks_for_bm25() -> list[dict]:
    """Pull every chunk out of Chroma so BM25 can build its own index over
    the same corpus. Fine at the scale of a personal project; for a much
    larger corpus you'd persist chunks separately instead of round-tripping
    through Chroma."""
    collection = get_collection()
    data = collection.get(include=["documents", "metadatas"])
    chunks = []
    for i in range(len(data["ids"])):
        chunks.append({
            "id": data["ids"][i],
            "text": data["documents"][i],
            "metadata": data["metadatas"][i],
        })
    return chunks

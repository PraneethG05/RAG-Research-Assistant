"""
Central configuration for the RAG Research Paper Assistant.
Edit these values to change models, paths, or retrieval behavior
without touching the rest of the codebase.
"""
from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_PAPERS_DIR = os.path.join(DATA_DIR, "papers", "raw")
CHROMA_DIR = os.path.join(DATA_DIR, "chroma_db")
METADATA_PATH = os.path.join(DATA_DIR, "papers_metadata.json")
CHUNKS_CACHE_PATH = os.path.join(DATA_DIR, "chunks_cache.json")

os.makedirs(RAW_PAPERS_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# LLM provider: "gemini" (Gemini API) or "ollama" (fully local)
# ---------------------------------------------------------------------------
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini")

# Gemini API settings. Needs a free API key from https://aistudio.google.com/app/apikey
# exported as GEMINI_API_KEY. Model names change often: gemini-3.8-flash was the
# newest Flash model at the time of writing. If it is retired, set GEMINI_MODEL
# to the current one from AI Studio, or use the alias "gemini-flash-latest".
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_MAX_RETRIES = 4         # retries with backoff when free-tier rate limits hit

# ---------------------------------------------------------------------------
# Ollama (local LLM) settings
# ---------------------------------------------------------------------------
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_LLM_MODEL = "llama3.1:8b"       # `ollama pull llama3.1:8b`
OLLAMA_TEMPERATURE = 0.1               # low temp -> more grounded, less creative

# ---------------------------------------------------------------------------
# Embedding model (runs locally via sentence-transformers, no API calls)
# ---------------------------------------------------------------------------
# bge-small is fast and good enough to develop with; swap to bge-large for
# quality once the pipeline works end to end.
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384  # 384 for bge-small, 1024 for bge-large

# Cross-encoder reranker (also local)
RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE_WORDS = 220        # target words per chunk
CHUNK_OVERLAP_WORDS = 40      # overlap between consecutive chunks in a section

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
DENSE_TOP_K = 20               # candidates pulled from vector store
BM25_TOP_K = 20                # candidates pulled from BM25
RRF_K = 60                     # reciprocal rank fusion constant (standard default)
RERANK_TOP_K = 8               # how many fused candidates go into the reranker
FINAL_TOP_K = 5                # how many chunks actually go into the LLM prompt
MAX_CHUNKS_PER_PAPER_SYNTHESIS = 3  # diversity cap for cross-paper synthesis

# Confidence gating: if the top reranker score is below this, the QA chain
# tells the user the answer may be unreliable instead of guessing.
LOW_CONFIDENCE_RERANK_THRESHOLD = 0.15

# ---------------------------------------------------------------------------
# Collection name in Chroma
# ---------------------------------------------------------------------------
CHROMA_COLLECTION_NAME = "research_paper_chunks"

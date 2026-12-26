# RAG Research Paper Assistant

A retrieval-augmented QA and literature-synthesis tool over arXiv papers,
built fully local/open-source — no paid APIs required.

## What it does

- **Ingests** papers from arXiv (by search query or explicit ID), parses PDFs
  section-by-section (Abstract, Methods, Results, ...), and chunks them
  intelligently.
- **Hybrid retrieval**: dense embedding search (sentence-transformers) +
  BM25 sparse search, combined with Reciprocal Rank Fusion.
- **Cross-encoder reranking** of fused candidates for higher precision.
- **Citation-grounded QA**: answers cite the exact paper/section/page they
  came from, and flag low-confidence answers instead of guessing.
- **Cross-paper synthesis**: compares/contrasts how multiple papers approach
  the same topic, with a diversity cap so one paper can't dominate the answer.
- **Evaluation harness**: precision@k / recall@k on a hand-labeled eval set,
  plus an LLM-as-judge faithfulness score — so retrieval and generation
  quality are actually measured, not just assumed.

## Architecture

```
arXiv API → PDF (PyMuPDF) → section-aware chunking
                                    │
                                    ▼
                    ┌── dense embeddings (bge-small) → ChromaDB
                    │
                    └── BM25 (rank_bm25)
                                    │
                                    ▼
                    Reciprocal Rank Fusion (hybrid_retriever.py)
                                    │
                                    ▼
                    Cross-encoder reranking (bge-reranker-base)
                                    │
                                    ▼
                    Local LLM generation (Ollama) with citations
```

## Setup

### 1. Choose your LLM backend

**Option A: Gemini API (default).** Create a free key at
https://aistudio.google.com/app/apikey, then:
```bash
export GEMINI_API_KEY="your-key"        # Windows PowerShell: $env:GEMINI_API_KEY="your-key"
export GEMINI_MODEL="gemini-3.8-flash"  # optional: use whatever Flash model AI Studio lists
```
Note: a Gemini Pro / Google AI Pro subscription covers the Gemini app only. The API
key is separate, and the free tier is rate-limited (the code retries on 429s).

**Option B: fully local with Ollama** (set `LLM_PROVIDER=ollama`):

### 1. Install Ollama and pull a model
```bash
# https://ollama.com/download
ollama serve                 # run the local server
ollama pull llama3.1:8b      # or any model you prefer — update config.py to match
```

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```
> First run will also download the embedding model (`BAAI/bge-small-en-v1.5`)
> and reranker (`BAAI/bge-reranker-base`) from Hugging Face automatically
> (a few hundred MB, one-time).

### 3. Ingest some papers
```bash
python pipeline.py --query "retrieval augmented generation" --max-results 5
# or
python pipeline.py --ids 2005.11401 2312.10997
```

### 4. Launch the app
```bash
streamlit run app.py
```

## Evaluating retrieval & answer quality

1. Ingest a few papers first (step 3 above).
2. Find real chunk IDs to build a gold set:
   ```bash
   python -c "from retrieval.vector_store import get_all_chunks_for_bm25; [print(c['id']) for c in get_all_chunks_for_bm25()]"
   ```
3. Fill in `evaluation/eval_dataset.json` with real questions + the chunk IDs
   that should be retrieved for each.
4. Run:
   ```bash
   python -m evaluation.eval_harness
   ```
   This prints average precision@k, recall@k, and an LLM-judged faithfulness
   score (0-10) across your eval set.

## Project structure

```
config.py                  # all tunable settings in one place
ingestion/
  arxiv_fetcher.py          # search/download papers from arXiv
  pdf_parser.py              # section-aware PDF parsing (PyMuPDF)
  chunker.py                  # section-aware chunking with overlap
retrieval/
  embeddings.py              # local sentence-transformers embedding model
  vector_store.py             # ChromaDB wrapper
  bm25_retriever.py            # BM25 sparse retrieval
  hybrid_retriever.py           # Reciprocal Rank Fusion of dense + BM25
  reranker.py                    # cross-encoder reranking
generation/
  llm.py                     # Ollama chat wrapper
  qa_chain.py                  # citation-grounded single-query QA
  synthesis.py                   # cross-paper literature-review synthesis
evaluation/
  eval_harness.py            # precision@k/recall@k + faithfulness scoring
  eval_dataset.json            # hand-labeled eval questions (fill this in)
pipeline.py                # CLI ingestion entry point
app.py                     # Streamlit UI
```

## Notes / things to extend further

- Swap `EMBEDDING_MODEL_NAME` in `config.py` to `BAAI/bge-large-en-v1.5` for
  better retrieval quality at the cost of speed.
- The eval harness deliberately avoids RAGAS's default OpenAI dependency to
  stay fully local — RAGAS can be wired up later by pointing its LLM wrapper
  at Ollama if you want a more standardized eval suite.
- BM25 index is rebuilt in memory from the current corpus; fine at
  personal-project scale, would need persistence at larger scale.

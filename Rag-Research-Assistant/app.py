"""
Streamlit UI for the RAG Research Paper Assistant.

Run with:  streamlit run app.py
Requires:  Ollama running locally with OLLAMA_LLM_MODEL pulled (see config.py)
"""
from __future__ import annotations

import streamlit as st

import config
from ingestion.arxiv_fetcher import fetch_by_query, fetch_by_ids, list_ingested_papers
from ingestion.pdf_parser import extract_sections
from ingestion.chunker import chunk_paper
from retrieval.vector_store import add_chunks, collection_size
from retrieval.bm25_retriever import build_index
from generation.qa_chain import answer_question
from generation.synthesis import synthesize_topic

st.set_page_config(page_title="RAG Research Paper Assistant", layout="wide")
st.title("📄 RAG Research Paper Assistant")
st.caption("Hybrid retrieval (dense + BM25) + cross-encoder reranking, running fully local via Ollama.")

if "bm25_built" not in st.session_state:
    st.session_state.bm25_built = False

tab_ingest, tab_ask, tab_synthesis, tab_library = st.tabs(
    ["📥 Ingest Papers", "❓ Ask a Question", "🔬 Cross-Paper Synthesis", "📚 Library"]
)

# ---------------------------------------------------------------------------
with tab_ingest:
    st.subheader("Add papers to your library")
    mode = st.radio("Fetch by:", ["Search query", "Explicit arXiv IDs"], horizontal=True)

    if mode == "Search query":
        query = st.text_input("arXiv search query", placeholder="e.g. retrieval augmented generation")
        max_results = st.slider("Max papers to fetch", 1, 15, 5)
        if st.button("Fetch & Ingest", type="primary", disabled=not query):
            with st.spinner("Fetching from arXiv and downloading PDFs..."):
                papers = fetch_by_query(query, max_results=max_results)
            progress = st.progress(0.0, text="Parsing & indexing...")
            for i, paper in enumerate(papers):
                sections = extract_sections(paper["local_pdf_path"])
                chunks = chunk_paper(paper, sections)
                add_chunks(chunks)
                progress.progress((i + 1) / len(papers), text=f"Indexed: {paper['title'][:60]}")
            build_index()
            st.session_state.bm25_built = True
            st.success(f"Ingested {len(papers)} papers, {collection_size()} chunks in index.")

    else:
        ids_raw = st.text_input("arXiv IDs (comma-separated)", placeholder="2005.11401, 2312.10997")
        if st.button("Fetch & Ingest", type="primary", disabled=not ids_raw):
            ids = [i.strip() for i in ids_raw.split(",") if i.strip()]
            with st.spinner("Fetching from arXiv and downloading PDFs..."):
                papers = fetch_by_ids(ids)
            progress = st.progress(0.0, text="Parsing & indexing...")
            for i, paper in enumerate(papers):
                sections = extract_sections(paper["local_pdf_path"])
                chunks = chunk_paper(paper, sections)
                add_chunks(chunks)
                progress.progress((i + 1) / len(papers), text=f"Indexed: {paper['title'][:60]}")
            build_index()
            st.session_state.bm25_built = True
            st.success(f"Ingested {len(papers)} papers, {collection_size()} chunks in index.")

# ---------------------------------------------------------------------------
with tab_ask:
    st.subheader("Ask a grounded, cited question")
    papers = list_ingested_papers()
    paper_options = {"All papers": None, **{p["title"][:70]: p["arxiv_id"] for p in papers}}
    section_options = ["Any section", "abstract", "introduction", "related_work",
                        "methods", "experiments", "results", "discussion", "conclusion"]

    col1, col2 = st.columns(2)
    with col1:
        selected_paper_label = st.selectbox("Restrict to paper", list(paper_options.keys()))
    with col2:
        selected_section = st.selectbox("Restrict to section", section_options)

    question = st.text_area("Your question", placeholder="What method does this paper use to reduce hallucination?")

    if st.button("Ask", type="primary", disabled=not question):
        if not st.session_state.bm25_built:
            build_index()
            st.session_state.bm25_built = True
        with st.spinner("Retrieving, reranking, generating..."):
            result = answer_question(
                question,
                paper_id=paper_options[selected_paper_label],
                section=None if selected_section == "Any section" else selected_section,
            )
        st.markdown("### Answer")
        st.write(result["answer"])
        st.markdown("### Sources")
        for s in result["sources"]:
            st.markdown(
                f"**[{s['citation_index']}]** {s['title']} — *{s['section']}*, "
                f"p.{s['page_start']} (relevance: {s['rerank_score']})"
            )

# ---------------------------------------------------------------------------
with tab_synthesis:
    st.subheader("Synthesize across multiple papers")
    st.caption("Retrieves and compares evidence across your whole library, not just one paper.")
    topic = st.text_input("Topic to synthesize", placeholder="e.g. approaches to reducing hallucination in RAG")

    if st.button("Synthesize", type="primary", disabled=not topic):
        if not st.session_state.bm25_built:
            build_index()
            st.session_state.bm25_built = True
        with st.spinner("Retrieving across papers and synthesizing..."):
            result = synthesize_topic(topic)
        st.markdown(f"### Synthesis (covering {result['papers_covered']} papers)")
        st.write(result["synthesis"])
        st.markdown("### Sources")
        for s in result["sources"]:
            st.markdown(f"**[{s['citation_index']}]** {s['title']} — *{s['section']}*")

# ---------------------------------------------------------------------------
with tab_library:
    st.subheader("Ingested papers")
    papers = list_ingested_papers()
    st.metric("Total chunks indexed", collection_size())
    for p in papers:
        with st.expander(p["title"]):
            st.write(f"**arXiv ID:** {p['arxiv_id']}")
            st.write(f"**Authors:** {', '.join(p['authors'])}")
            st.write(f"**Published:** {p['published']}")
            st.write(p["abstract"])

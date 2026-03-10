"""
RAG Data Chatbot — main Streamlit application.
"""
from __future__ import annotations

import os

# Fix: Keras 3 is not yet supported by transformers/sentence-transformers.
# Setting this env var makes transformers use the backwards-compatible tf-keras
# package instead. Must be set before any transformers/sentence-transformers import.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

# Load .env file if present (local dev). .env is in .gitignore — never committed.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed; rely on shell env vars

from pathlib import Path

import streamlit as st

from utils.claude_client import generate_answer
from utils.document_processor import process_documents, process_local_files
from utils.vector_store import VectorStore

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG Data Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .source-card {
        background: #f0f2f6;
        border-left: 4px solid #4e8cff;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size: 0.85rem;
    }
    .source-header {
        font-weight: 700;
        color: #1a73e8;
        margin-bottom: 4px;
    }
    .source-score {
        color: #888;
        font-size: 0.78rem;
    }
    .chunk-text {
        color: #444;
        line-height: 1.5;
    }
    .stats-box {
        background: #e8f4f8;
        border-radius: 8px;
        padding: 10px;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session-state initialisation
# ---------------------------------------------------------------------------
defaults = {
    "messages": [],
    "vector_store": None,
    "processed_docs": [],
    "api_key": os.environ.get("ANTHROPIC_API_KEY", ""),
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

SAMPLE_DOCS_DIR = Path(__file__).parent / "sample_docs"


# ---------------------------------------------------------------------------
# Helper: rebuild vector store from uploaded files
# ---------------------------------------------------------------------------
def _index_files(uploaded_files) -> None:
    with st.spinner("Extracting text and building vector index…"):
        chunks = process_documents(uploaded_files)
        if not chunks:
            st.error("No text could be extracted. Please check your files.")
            return
        vs = VectorStore()
        vs.add_documents(chunks)
        st.session_state.vector_store = vs
        st.session_state.processed_docs = list({uf.name for uf in uploaded_files})
        st.success(
            f"Indexed **{vs.total_chunks}** chunks from "
            f"**{len(vs.indexed_documents)}** document(s)."
        )


def _index_sample_docs() -> None:
    if not SAMPLE_DOCS_DIR.exists():
        st.warning("Sample docs directory not found.")
        return
    paths = list(SAMPLE_DOCS_DIR.glob("*.*"))
    if not paths:
        st.warning("No sample documents found.")
        return
    with st.spinner("Loading sample documents…"):
        chunks = process_local_files(paths)
        if not chunks:
            st.error("No text extracted from sample documents.")
            return
        vs = VectorStore()
        vs.add_documents(chunks)
        st.session_state.vector_store = vs
        st.session_state.processed_docs = [p.name for p in paths]
        st.success(
            f"Loaded **{vs.total_chunks}** chunks from "
            f"**{len(paths)}** sample document(s)."
        )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🤖 RAG Chatbot")
    st.caption("Retrieval-Augmented Generation powered by Claude")

    st.divider()

    # --- API Key ---
    st.subheader("🔑 API Key")
    api_input = st.text_input(
        "Anthropic API Key",
        value=st.session_state.api_key,
        type="password",
        placeholder="sk-ant-…",
        help="Your key is only stored in session memory and never sent anywhere except Anthropic.",
    )
    if api_input:
        st.session_state.api_key = api_input

    st.divider()

    # --- Document upload ---
    st.subheader("📂 Documents")
    uploaded = st.file_uploader(
        "Upload files",
        type=["pdf", "txt", "csv"],
        accept_multiple_files=True,
        help="Supported: PDF, TXT, CSV",
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("⚡ Process", use_container_width=True, disabled=not uploaded):
            _index_files(uploaded)
    with col2:
        if st.button("🗂 Samples", use_container_width=True):
            _index_sample_docs()

    # --- Index status ---
    if st.session_state.vector_store is not None:
        st.divider()
        st.subheader("📊 Index Status")
        vs: VectorStore = st.session_state.vector_store
        st.metric("Total chunks", vs.total_chunks)
        st.metric("Documents", len(vs.indexed_documents))
        with st.expander("Document list"):
            for doc in vs.indexed_documents:
                st.write(f"📄 {doc}")

    st.divider()

    # --- Clear chat ---
    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.title("💬 RAG Data Chatbot")
st.caption(
    "Upload documents in the sidebar, then ask questions. "
    "Answers are grounded in your documents via similarity search + Claude."
)

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📖 Sources ({len(msg['sources'])} excerpts)"):
                for src in msg["sources"]:
                    relevance_pct = min(int(src["score"] * 100), 100)
                    st.markdown(
                        f"""
                        <div class="source-card">
                            <div class="source-header">📄 {src['document']} &nbsp;·&nbsp; Section {src['chunk_id'] + 1}</div>
                            <div class="source-score">Relevance: {relevance_pct}%</div>
                            <hr style="margin:6px 0;border:none;border-top:1px solid #ddd;">
                            <div class="chunk-text">{src['text'][:350]}{"…" if len(src['text']) > 350 else ""}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

# Chat input
prompt = st.chat_input("Ask a question about your documents…")

if prompt:
    # Guard: API key
    if not st.session_state.api_key:
        st.error("Please enter your Anthropic API key in the sidebar.")
        st.stop()

    # Guard: vector store
    if st.session_state.vector_store is None:
        st.error("Please upload and process documents (or load sample docs) before chatting.")
        st.stop()

    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer…"):
            relevant_chunks = st.session_state.vector_store.similarity_search(prompt, k=4)
            try:
                answer = generate_answer(prompt, relevant_chunks, st.session_state.api_key)
            except Exception as exc:
                answer = f"⚠️ Error calling Claude API: {exc}"
                relevant_chunks = []

        st.markdown(answer)

        if relevant_chunks:
            with st.expander(f"📖 Sources ({len(relevant_chunks)} excerpts)"):
                for src in relevant_chunks:
                    relevance_pct = min(int(src["score"] * 100), 100)
                    st.markdown(
                        f"""
                        <div class="source-card">
                            <div class="source-header">📄 {src['document']} &nbsp;·&nbsp; Section {src['chunk_id'] + 1}</div>
                            <div class="source-score">Relevance: {relevance_pct}%</div>
                            <hr style="margin:6px 0;border:none;border-top:1px solid #ddd;">
                            <div class="chunk-text">{src['text'][:350]}{"…" if len(src['text']) > 350 else ""}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # Persist in session
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": relevant_chunks,
        }
    )

"""Streamlit demo.  Run with:  streamlit run app.py"""
import tempfile
from pathlib import Path

import streamlit as st

from src import config
from src.rag import RagPipeline

st.set_page_config(page_title="HR Policy Assistant", page_icon="📄", layout="wide")
st.title("📄 Enterprise HR Policy Assistant (RAG)")
st.caption("Answers come only from the indexed policy documents. Synthetic company: Orbit Labs Pvt. Ltd.")


@st.cache_resource(show_spinner="Building the index...")
def load_pipeline():
    return RagPipeline()


rag = load_pipeline()

with st.sidebar:
    st.header("Settings")
    provider = st.selectbox("Answer generator", ["none", "anthropic", "ollama"],
                            index=["none", "anthropic", "ollama"].index(config.LLM_PROVIDER)
                            if config.LLM_PROVIDER in ("none", "anthropic", "ollama") else 0,
                            help="'none' returns an extractive answer without calling any LLM.")
    rag.top_k = st.slider("Passages to retrieve (top-k)", 1, 6, rag.top_k)
    rag.min_score = st.slider("Minimum similarity score", 0.0, 0.8, float(rag.min_score), 0.01)
    rag.min_coverage = st.slider("Minimum term coverage", 0.0, 1.0, float(rag.min_coverage), 0.05)
    st.write(f"Embedder: **{rag.embedder.name}** | Chunks: **{len(rag.chunks)}**")
    upload = st.file_uploader("Add a document (PDF, TXT or HTML)", type=["pdf", "txt", "md", "html"])
    if upload is not None and st.button("Add to knowledge base"):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / upload.name
            target.write_bytes(upload.getbuffer())
            try:
                rag.add_file(target)
                st.success(f"Added {upload.name}. Now {len(rag.chunks)} chunks.")
            except Exception as exc:
                st.error(f"Could not add the file: {exc}")

examples = ["How many casual leave days do I get?", "What is the notice period for a confirmed employee?",
            "Do we get ESOPs?"]
cols = st.columns(len(examples))
for col, ex in zip(cols, examples):
    if col.button(ex):
        st.session_state["q"] = ex

question = st.text_input("Ask an HR policy question", key="q")
if question:
    with st.spinner("Searching the policies..."):
        result = rag.ask(question, provider=provider)
    if result.abstained:
        st.warning(result.answer)
    else:
        st.success(result.answer)
    st.caption(f"Decision: {'abstained' if result.abstained else 'answered'} - {result.reason} "
               f"(generator: {result.provider})")
    st.subheader("Evidence")
    for i, (chunk, score) in enumerate(result.evidence, 1):
        with st.expander(f"[{i}] {chunk.source} > {chunk.section}  (score {score:.2f})", expanded=not result.abstained and i == 1):
            st.write(chunk.text)

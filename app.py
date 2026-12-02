"""Streamlit RAG app:  streamlit run app.py"""

from pathlib import Path

import streamlit as st

from rag import config
from rag.pdf_loader import list_pdfs, save_upload
from rag.qa import ask, summarize
from rag.vector_store import file_fingerprint, get_or_build_index

st.set_page_config(page_title="PDF Q&A Assistant", page_icon="📄")
st.title("📄 PDF Q&A Assistant")


@st.cache_resource(show_spinner=False)
def load_index(pdf_path: str, fingerprint: str):
    # fingerprint is part of the cache key, so a replaced file is re-indexed
    return get_or_build_index(Path(pdf_path))


def show_result(result: dict) -> None:
    st.write(result["answer"])
    with st.expander(f"Sources ({len(result['sources'])} chunks)"):
        for doc in result["sources"]:
            st.caption(f"{doc.metadata.get('source')} - chunk {doc.metadata.get('chunk')}")
            st.text(doc.page_content[:500])


# --- Sidebar: upload or pick a PDF from data/ ---
with st.sidebar:
    st.header("Document")
    uploaded = st.file_uploader("Upload a PDF", type="pdf")
    if uploaded:
        saved = save_upload(uploaded.name, uploaded.getvalue())
        st.success(f"Saved to data/{saved.name}")

    pdfs = list_pdfs()
    if not pdfs:
        st.info("Upload a PDF, or put one in the data/ folder.")
        st.stop()

    names = [p.name for p in pdfs]
    default = names.index(uploaded.name) if uploaded and uploaded.name in names else 0
    selected = pdfs[st.selectbox("Choose a PDF", range(len(pdfs)),
                                 index=default, format_func=lambda i: names[i])]
    st.caption(f"Model: {config.LLM_MODEL} · Search: {config.RETRIEVAL_MODE}")

# --- Build or load the index ---
try:
    with st.spinner(f"Indexing {selected.name} ..."):
        store = load_index(str(selected), file_fingerprint(selected))
except Exception as exc:
    st.error(f"Could not index the PDF: {exc}")
    st.stop()

# --- Main area ---
summary_tab, ask_tab = st.tabs(["📌 Summary", "💬 Ask a question"])

with summary_tab:
    if st.button("Summarize document"):
        with st.spinner("Summarizing ..."):
            show_result(summarize(store))

with ask_tab:
    question = st.text_input("Your question")
    if st.button("Ask") and question.strip():
        with st.spinner("Thinking ..."):
            show_result(ask(store, question))

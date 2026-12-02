"""Retrieve relevant chunks and ask the LLM to answer from them."""

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

from rag import config
from rag.models import get_llm
from rag.retrievers import get_retriever

SUMMARY_QUESTION = "Please summarize this document based on its key topics."

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions about a document. Use only the context below. "
     "If the answer is not in the context, say you don't know.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])


def ask(store: Chroma, question: str, k: int = config.TOP_K) -> dict:
    """Return {'answer': str, 'sources': [Document, ...]}."""
    docs = get_retriever(store, k).invoke(question)
    context = "\n\n---\n\n".join(d.page_content for d in docs)

    reply = (PROMPT | get_llm()).invoke({"context": context, "question": question})
    return {"answer": reply.text, "sources": docs}


def summarize(store: Chroma) -> dict:
    return ask(store, SUMMARY_QUESTION)

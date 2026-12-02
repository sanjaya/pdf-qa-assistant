"""Search methods: vector (meaning), BM25 (keywords), or hybrid (both).

Pick one with RETRIEVAL_MODE in .env.
"""

import re

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from rank_bm25 import BM25Okapi

from rag import config


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, so 'Revenue,' matches 'revenue'."""
    return re.findall(r"\w+", text.lower())


class BM25Retriever(BaseRetriever):
    """Keyword search over a fixed set of chunks, scored with BM25."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    docs: list[Document]
    index: BM25Okapi
    k: int = 5

    @classmethod
    def from_documents(cls, docs: list[Document], k: int = 5) -> "BM25Retriever":
        return cls(docs=docs, index=BM25Okapi([tokenize(d.page_content) for d in docs]), k=k)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        scores = self.index.get_scores(tokenize(query))
        ranked = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)
        # Leave out chunks that share no words with the question.
        return [self.docs[i] for i in ranked[: self.k] if scores[i] > 0]


# One BM25 index per PDF, built from the chunks already stored in Chroma.
_bm25_cache: dict[str, BM25Retriever] = {}


def _bm25_for(store: Chroma, k: int) -> BM25Retriever:
    key = f"{store._collection.name}:{k}"
    if key not in _bm25_cache:
        data = store.get(include=["documents", "metadatas"])
        docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(data["documents"], data["metadatas"])
        ]
        _bm25_cache[key] = BM25Retriever.from_documents(docs, k=k)
    return _bm25_cache[key]


def get_retriever(store: Chroma, k: int = config.TOP_K, mode: str = config.RETRIEVAL_MODE):
    """Return a retriever for the chosen mode: vector, bm25 or hybrid."""
    if mode not in config.RETRIEVAL_MODES:
        raise ValueError(f"mode must be one of {config.RETRIEVAL_MODES}, got {mode!r}")

    vector = store.as_retriever(search_type="similarity", search_kwargs={"k": k})
    if mode == "vector":
        return vector

    bm25 = _bm25_for(store, k)
    if mode == "bm25":
        return bm25

    # Hybrid: merge both ranked lists with Reciprocal Rank Fusion.
    # Raise the first weight to favour exact keyword matches.
    return EnsembleRetriever(retrievers=[bm25, vector], weights=[0.5, 0.5])

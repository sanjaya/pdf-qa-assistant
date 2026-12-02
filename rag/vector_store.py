"""Chunking, embedding and storing a PDF in Chroma."""

import hashlib
from pathlib import Path

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag import config
from rag.models import get_embeddings
from rag.pdf_loader import extract_pdf_text


def split_text(text: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    return splitter.split_text(text)


def file_fingerprint(pdf_path: Path) -> str:
    """Short hash of the file contents, so each PDF gets its own index."""
    return hashlib.sha1(Path(pdf_path).read_bytes()).hexdigest()[:12]


def index_settings_key() -> str:
    """Short hash of the settings that shape an index (embedding model, chunking)."""
    settings = f"{config.EMBEDDING_MODEL}|{config.CHUNK_SIZE}|{config.CHUNK_OVERLAP}"
    return hashlib.sha1(settings.encode()).hexdigest()[:8]


def get_or_build_index(pdf_path: Path) -> Chroma:
    """Load the index for this PDF, or build it the first time.

    The collection is named after the file's contents and the index settings,
    so the same PDF is only embedded once, even across restarts, and changing
    EMBEDDING_MODEL, CHUNK_SIZE or CHUNK_OVERLAP builds a fresh index.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    store = Chroma(
        collection_name=f"pdf_{file_fingerprint(pdf_path)}_{index_settings_key()}",
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
    )

    already_indexed = len(store.get(limit=1)["ids"]) > 0
    if not already_indexed:
        text = extract_pdf_text(pdf_path)
        if not text.strip():
            raise ValueError(f"No text found in {pdf_path.name}. Is it a scanned PDF?")
        chunks = split_text(text)
        store.add_texts(
            chunks,
            metadatas=[{"source": pdf_path.name, "chunk": i} for i in range(len(chunks))],
        )
    return store

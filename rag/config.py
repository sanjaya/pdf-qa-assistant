"""All settings in one place, read from the .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _path(env_name: str, default: str) -> Path:
    """Read a path from .env; relative paths are taken from the project folder."""
    p = Path(os.getenv(env_name, default))
    return p if p.is_absolute() else PROJECT_ROOT / p


# --- Models ---
API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "claude-opus-5-5")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")  # local model

# --- Folders ---
DATA_DIR = _path("DATA_DIR", "data")            # PDFs live here
CHROMA_DIR = _path("CHROMA_DIR", "chroma_index")  # vector index lives here
PDF_PATH = _path("PDF_PATH", "") if os.getenv("PDF_PATH") else None  # used by ragagent.py

# --- RAG tuning ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
TOP_K = int(os.getenv("TOP_K", "5"))
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid").lower()  # vector | bm25 | hybrid
RETRIEVAL_MODES = ("vector", "bm25", "hybrid")
if RETRIEVAL_MODE not in RETRIEVAL_MODES:
    raise ValueError(f"RETRIEVAL_MODE must be one of {RETRIEVAL_MODES}, got {RETRIEVAL_MODE!r}")

DATA_DIR.mkdir(parents=True, exist_ok=True)


def require_api_key() -> None:
    if not API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY is missing. Copy .env.example to .env and fill it in.")

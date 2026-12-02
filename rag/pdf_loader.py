"""Reading PDFs and managing the data/ folder."""

from pathlib import Path

from pdfminer.high_level import extract_text

from rag import config


def extract_pdf_text(pdf_path: Path) -> str:
    """Return all text in the PDF (empty for scanned/image-only PDFs)."""
    return extract_text(str(pdf_path))


def save_upload(file_name: str, data: bytes, data_dir: Path = config.DATA_DIR) -> Path:
    """Save an uploaded PDF into the data folder and return its path."""
    target = data_dir / Path(file_name).name  # .name strips any folder parts
    target.write_bytes(data)
    return target


def list_pdfs(data_dir: Path = config.DATA_DIR) -> list[Path]:
    """All PDFs in the data folder, sorted by name."""
    return sorted(data_dir.glob("*.pdf"))

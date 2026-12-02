"""Command-line RAG: uses the PDF named in PDF_PATH (.env).

    python ragagent.py                        # summarize the PDF
    python ragagent.py "What are the risks?"  # ask a question
"""

import sys

from rag import config
from rag.qa import ask, summarize
from rag.vector_store import get_or_build_index


def main() -> None:
    if config.PDF_PATH is None:
        sys.exit("Set PDF_PATH in .env, e.g. PDF_PATH=data/sample.pdf")

    print(f"Indexing {config.PDF_PATH.name} ...")
    store = get_or_build_index(config.PDF_PATH)

    question = " ".join(sys.argv[1:]).strip()
    result = ask(store, question) if question else summarize(store)

    print("\n=== Answer ===\n")
    print(result["answer"])
    print("\n=== Sources ===")
    for doc in result["sources"]:
        print(f"- {doc.metadata.get('source')} (chunk {doc.metadata.get('chunk')})")


if __name__ == "__main__":
    main()

# PDF Q&A Assistant (pdf-qa-assistant)

Upload a PDF and ask questions about it. The app splits the PDF into chunks, finds the
chunks most relevant to each question, and has Claude answer from those chunks only
(Retrieval-Augmented Generation, RAG).

- **Answers:** Claude, through LangChain (`langchain-anthropic`).
- **Embeddings:** a local HuggingFace model, so no extra API key is needed.
- **Search:** vector (meaning), BM25 (keywords), or hybrid (both, the default).

The only key you need is a Claude API key.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in ANTHROPIC_API_KEY
```

The first run downloads the embedding model (about 130 MB) once.

## Run

```bash
streamlit run app.py                     # web UI
python ragagent.py                       # command line: summarize the PDF in PDF_PATH
python ragagent.py "What are the risks?" # command line: ask a question
```

## Web UI (Streamlit)

[`app.py`](app.py) is the web front end, built with [Streamlit](https://streamlit.io).
`streamlit run app.py` opens it in your browser at http://localhost:8501.

- **Sidebar:** upload a PDF (it is saved to `data/`) or choose one already in `data/`.
  The sidebar also shows the Claude model and search mode in use.
- **Summary tab:** click **Summarize document** for an overview of the PDF.
- **Ask a question tab:** type a question and click **Ask**. Under each answer, a
  **Sources** section shows the chunks of the PDF the answer was based on.

The first time you open a PDF, the app indexes it, which can take a moment. After
that the index is reused, both while the app is running and after a restart, so
switching between PDFs is quick.

## How it works

```
PDF ─► extract text ─► split into chunks ─► embed ─► Chroma index (chroma_index/)
                                                          │
Question ─► search (vector / BM25 / hybrid) ─► top chunks ┘
                                │
                                └─► Claude answers from those chunks only
```

1. **Read:** `pdfminer` extracts the text ([`rag/pdf_loader.py`](rag/pdf_loader.py)).
2. **Split:** the text is cut into chunks of about 1000 characters, each overlapping
   the last by 200 ([`rag/vector_store.py`](rag/vector_store.py)).
3. **Index:** each chunk is embedded and stored in Chroma. Each PDF gets its own
   index, so it is embedded only once.
4. **Search:** the question is matched against the chunks; see
   [Search modes](#search-modes) ([`rag/retrievers.py`](rag/retrievers.py)).
5. **Answer:** the top chunks and the question are sent to Claude, which is told to
   answer only from them and to say so if the answer isn't there
   ([`rag/qa.py`](rag/qa.py)).

## Search modes

Set `RETRIEVAL_MODE` in `.env` to choose how chunks are found for each question.

| Mode | How it matches | Good at | Weak at |
|---|---|---|---|
| `vector` | Meaning, using embeddings | Paraphrases: "earn" finds "revenue" | Exact codes, numbers, names |
| `bm25` | Shared keywords, scored by BM25 | Exact terms: "Clause 14.3", "ISO 27001" | Different wording for the same idea |
| `hybrid` (default) | Runs both and merges the results | Both kinds of question | Sends a few more chunks to Claude |

**BM25** is the classic search-engine ranking. A chunk scores higher when it contains
the question's words, especially words that are **rare** in the PDF. A word such as
"the" counts for almost nothing; a word such as "27001" counts for a lot. Very long
chunks don't win just by containing more words. Words are lowercased and punctuation
is ignored, so "Revenue," matches "revenue".

**Hybrid** merges the two ranked lists with Reciprocal Rank Fusion
(LangChain's `EnsembleRetriever`). A chunk near the top of either list is kept, and a
chunk near the top of both ranks highest. Because the two lists can differ, hybrid
can return up to `2 × TOP_K` chunks.

The BM25 index is built in memory from the chunks already stored in Chroma, the first
time a PDF is searched after each start. This takes well under a second per PDF.

**Comparing modes:** change `RETRIEVAL_MODE`, restart the app, ask the same question
in each mode, and compare the **Sources** under each answer.

## Settings (`.env`)

| Setting | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | (required) | Your Claude API key |
| `LLM_MODEL` | `claude-opus-5-5` | Claude model; cheaper options: `claude-sonnet-5-5`, `claude-haiku-5-5` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local HuggingFace embedding model |
| `HF_TOKEN` | (optional) | HuggingFace read token, for faster model downloads |
| `RETRIEVAL_MODE` | `hybrid` | `vector`, `bm25` or `hybrid` |
| `TOP_K` | `5` | Chunks returned by each search method |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Characters shared between neighbouring chunks |
| `PDF_PATH` | (none) | PDF used by `ragagent.py` |
| `DATA_DIR` | `data` | Where PDFs are stored |
| `CHROMA_DIR` | `chroma_index` | Where the vector index is stored |

Changing `EMBEDDING_MODEL`, `CHUNK_SIZE` or `CHUNK_OVERLAP` builds a fresh index
automatically. To reclaim disk space from old indexes, delete `chroma_index/`.

## Project layout

```
app.py              Streamlit web UI
ragagent.py         Command-line version
rag/
  config.py         Settings, read from .env
  pdf_loader.py     PDF text extraction and the data/ folder
  vector_store.py   Chunking, embedding and the Chroma index
  retrievers.py     Vector, BM25 and hybrid search
  models.py         Claude chat model and embedding model
  qa.py             Prompt, retrieval and answering
data/               PDFs you upload or add (not committed)
chroma_index/       Generated index (not committed)
```

## Notes

- **Scanned PDFs** (images only) have no text to extract, so they can't be indexed.
- **"You are sending unauthenticated requests to the HF Hub"** is a harmless warning.
  Set `HF_TOKEN` in `.env` to remove it.

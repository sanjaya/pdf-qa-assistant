"""Creates the chat model and the embedding model (once, then reused)."""

from functools import lru_cache

from langchain_anthropic import ChatAnthropic
from langchain_huggingface import HuggingFaceEmbeddings

from rag import config


@lru_cache
def get_llm() -> ChatAnthropic:
    config.require_api_key()
    return ChatAnthropic(
        model=config.LLM_MODEL,
        api_key=config.API_KEY,
        max_tokens=16000,
        # No temperature: current Claude models reject sampling parameters.
    )


@lru_cache
def get_embeddings() -> HuggingFaceEmbeddings:
    # Runs locally - Anthropic has no embeddings API. The model is
    # downloaded once on first use and cached by HuggingFace.
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)

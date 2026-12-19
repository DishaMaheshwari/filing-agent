"""Embedding model: loading, document embedding, query embedding."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from filing_agent import config

MODEL_ID = "BAAI/bge-base-en-v1.5"
MODEL_DIR = Path(config.DATA_DIR) / "models" / "bge-base-en-v1.5-st"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BATCH_SIZE = 64


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load once per process. Downloads on the very first run, then uses the local copy."""
    if MODEL_DIR.exists():
        return SentenceTransformer(str(MODEL_DIR))
    model = SentenceTransformer(MODEL_ID)
    model.save(str(MODEL_DIR))
    return model


def embed_documents(texts: list[str]) -> np.ndarray:
    """Documents get NO prefix. Returns (n, 768) float32, L2-normalised."""
    return get_model().encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True)


def embed_query(question: str, use_prefix: bool = True) -> np.ndarray:
    """Queries get the instruction prefix. `use_prefix=False` exists only for experiments."""
    text = QUERY_PREFIX + question if use_prefix else question
    return get_model().encode(text, normalize_embeddings=True)
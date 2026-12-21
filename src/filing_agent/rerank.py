"""Cross-encoder reranking: re-score the fused candidates with a model that reads question and chunk together."""
import logging
from functools import lru_cache
from pathlib import Path

from sentence_transformers import CrossEncoder

from filing_agent import config
from filing_agent.timing import stage

log = logging.getLogger(__name__)

RERANKERS = {
    "minilm": "cross-encoder/ms-marco-MiniLM-L6-v2",   # ~90 MB, English, fast
    "bge": "BAAI/bge-reranker-base",                    # ~1.1 GB, multilingual
}
DEFAULT_RERANKER = "minilm"
MODEL_ROOT = Path(config.DATA_DIR) / "models"
MAX_LENGTH = 512      # the model reads at most this many tokens per (question, chunk) pair
BATCH_SIZE = 16
TEXT_FIELD = "embed_text"   # what we score; "text" (the citation text) is the alternative to test


@lru_cache(maxsize=None)
def get_reranker(key: str = DEFAULT_RERANKER) -> CrossEncoder:
    """Load once per process and per model. Downloads on the first run, then loads from data/models."""
    if key not in RERANKERS:
        raise ValueError(f"unknown reranker {key!r}; choose from {sorted(RERANKERS)}")
    path = MODEL_ROOT / f"reranker-{key}"
    if path.exists():
        return CrossEncoder(str(path), max_length=MAX_LENGTH)
    model = CrossEncoder(RERANKERS[key], max_length=MAX_LENGTH)
    model.save(str(path))
    return model


def count_truncated(model, question: str, texts: list[str]) -> int:
    """How many (question, text) pairs are longer than MAX_LENGTH tokens and would lose their tail."""
    return sum(
        len(model.tokenizer(question, t, truncation=False)["input_ids"]) > MAX_LENGTH
        for t in texts
    )


def rerank(
    question: str,
    rows: list[dict],
    top_n: int = 5,
    model=None,
    text_field: str = TEXT_FIELD,
    timings: dict | None = None,
) -> list[dict]:
    """Re-score `rows` (best first, e.g. from search_hybrid) and return the best `top_n`.

    Each returned row is a copy with three added fields: `rerank_score` (comparable only
    within this call, and not across models), `rerank_rank` (new position) and `fused_rank`
    (position before reranking), so you can see what the reranker moved.
    With a `timings` dict it records rerank_tokenize (the length check) and rerank_predict.
    """
    if not rows:
        return []
    model = model or get_reranker()
    texts = [r[text_field] for r in rows]

    with stage(timings, "rerank_tokenize"):
        cut = count_truncated(model, question, texts)
    if cut:
        log.warning("%d of %d pairs exceed %d tokens: the end of those chunks was not read",
                    cut, len(texts), MAX_LENGTH)

    with stage(timings, "rerank_predict"):
        scores = model.predict([(question, t) for t in texts], batch_size=BATCH_SIZE)
    # sorted() is stable, so equal scores keep their fused order
    ordered = sorted(zip(rows, scores, range(1, len(rows) + 1)), key=lambda item: -item[1])
    return [
        {**row, "rerank_score": float(score), "rerank_rank": new_rank, "fused_rank": old_rank}
        for new_rank, (row, score, old_rank) in enumerate(ordered[:top_n], start=1)
    ]

"""Retrieval over the chunks table: dense, keyword, hybrid (fused) and hybrid + rerank.

Every search function takes an optional `timings` dict; when given, each stage adds its
milliseconds to it (see timing.py). The SQL stages include opening the connection.
"""
import logging

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from filing_agent import config, embed, fusion, rerank
from filing_agent.timing import stage

log = logging.getLogger(__name__)


def _filters(ticker, fiscal_year, item) -> tuple[list[str], dict]:
    """WHERE fragments and parameters shared by every retriever."""
    where, params = [], {}
    if ticker:
        where.append("ticker = %(ticker)s")
        params["ticker"] = ticker.upper()
    if fiscal_year:
        where.append("fiscal_year = %(fy)s")
        params["fy"] = fiscal_year
    if item:
        where.append("item = %(item)s")
        params["item"] = item.upper()
    return where, params


def search_dense(
    question: str,
    k: int = 5,
    ticker: str | None = None,
    fiscal_year: int | None = None,
    item: str | None = None,
    use_prefix: bool = True,
    timings: dict | None = None,
) -> list[dict]:
    """Top-k chunks by cosine similarity, optionally restricted to a company/year/item."""
    f_where, f_params = _filters(ticker, fiscal_year, item)
    where = ["embedding IS NOT NULL", *f_where]
    with stage(timings, "embed_query"):
        query_vector = embed.embed_query(question, use_prefix)
    params = {"q": query_vector, "k": k, **f_params}

    sql = f"""
        SELECT chunk_id, ticker, fiscal_year, item, char_start, char_end, text, embed_text,
               embedding <=> %(q)s AS distance
        FROM chunks
        WHERE {" AND ".join(where)}
        ORDER BY embedding <=> %(q)s
        LIMIT %(k)s
    """
    with stage(timings, "dense_sql"):
        with psycopg.connect(config.DATABASE_URL, row_factory=dict_row) as conn:
            register_vector(conn)
            rows = conn.execute(sql, params).fetchall()

    for r in rows:
        r["similarity"] = 1 - r.pop("distance")   # cosine distance -> similarity, higher = better
    return rows


RANK_NORMALIZATION = 0   # ts_rank's length-normalisation flag; 0 = none (32 gave identical results on the seed queries)


def search_keyword(
    question: str,
    k: int = 5,
    ticker: str | None = None,
    fiscal_year: int | None = None,
    item: str | None = None,
    timings: dict | None = None,
) -> list[dict]:
    """Top-k chunks by Postgres full-text rank. Any question word may match (OR), not all of them."""
    f_where, params = _filters(ticker, fiscal_year, item)
    params |= {"question": question, "k": k, "norm": RANK_NORMALIZATION}
    extra = "".join(f" AND {w}" for w in f_where)

    sql = f"""
        WITH q AS (
            SELECT replace(websearch_to_tsquery('english', %(question)s)::text, '&', '|')::tsquery AS tsq
        )
        SELECT chunk_id, ticker, fiscal_year, item, char_start, char_end, text, embed_text,
               ts_rank(fts, tsq, %(norm)s) AS score
        FROM chunks, q
        WHERE fts @@ tsq{extra}
        ORDER BY score DESC, chunk_id
        LIMIT %(k)s
    """
    with stage(timings, "keyword_sql"):
        with psycopg.connect(config.DATABASE_URL, row_factory=dict_row) as conn:
            return conn.execute(sql, params).fetchall()


CANDIDATES = 30   # how many results each retriever contributes before fusion


def search_hybrid(
    question: str,
    k: int = 30,
    ticker: str | None = None,
    fiscal_year: int | None = None,
    item: str | None = None,
    candidates: int = CANDIDATES,
    timings: dict | None = None,
) -> list[dict]:
    """Dense + keyword search fused with reciprocal rank fusion. Both see the same filters."""
    dense = search_dense(question, candidates, ticker, fiscal_year, item, timings=timings)
    keyword = search_keyword(question, candidates, ticker, fiscal_year, item, timings=timings)
    with stage(timings, "fuse"):
        return fusion.fuse_rrf({"dense": dense, "keyword": keyword}, top_n=k)


RERANK_DEPTH = 30   # how many fused candidates the cross-encoder re-scores


def search_reranked(
    question: str,
    k: int = 5,
    ticker: str | None = None,
    fiscal_year: int | None = None,
    item: str | None = None,
    depth: int = RERANK_DEPTH,
    reranker: str = rerank.DEFAULT_RERANKER,
    timings: dict | None = None,
) -> list[dict]:
    """Hybrid search, then a cross-encoder re-scores the top `depth` fused chunks; returns the best `k`.

    With a `timings` dict it records, in milliseconds: embed_query, dense_sql, keyword_sql, fuse,
    model_load (about 0 once the model is loaded), rerank_tokenize, rerank_predict and total.
    """
    with stage(timings, "total"):
        fused = search_hybrid(question, depth, ticker, fiscal_year, item, timings=timings)
        with stage(timings, "model_load"):
            model = rerank.get_reranker(reranker)
        results = rerank.rerank(question, fused, top_n=k, model=model, timings=timings)
    if timings is not None:
        log.info("search_reranked timings (ms): %s", {name: round(ms) for name, ms in timings.items()})
    return results

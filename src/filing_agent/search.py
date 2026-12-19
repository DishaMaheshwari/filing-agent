"""Vector search over the chunks table."""
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from filing_agent import config, embed


def search(
    question: str,
    k: int = 5,
    ticker: str | None = None,
    fiscal_year: int | None = None,
    item: str | None = None,
    use_prefix: bool = True,
) -> list[dict]:
    """Top-k chunks by cosine similarity, optionally restricted to a company/year/item."""
    where = ["embedding IS NOT NULL"]
    params: dict = {"q": embed.embed_query(question, use_prefix), "k": k}
    if ticker:
        where.append("ticker = %(ticker)s")
        params["ticker"] = ticker.upper()
    if fiscal_year:
        where.append("fiscal_year = %(fy)s")
        params["fy"] = fiscal_year
    if item:
        where.append("item = %(item)s")
        params["item"] = item.upper()

    sql = f"""
        SELECT chunk_id, ticker, fiscal_year, item, char_start, char_end, text,
               embedding <=> %(q)s AS distance
        FROM chunks
        WHERE {" AND ".join(where)}
        ORDER BY embedding <=> %(q)s
        LIMIT %(k)s
    """
    with psycopg.connect(config.DATABASE_URL, row_factory=dict_row) as conn:
        register_vector(conn)
        rows = conn.execute(sql, params).fetchall()

    for r in rows:
        r["similarity"] = 1 - r.pop("distance")   # cosine distance -> similarity, higher = better
    return rows
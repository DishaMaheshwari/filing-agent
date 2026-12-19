"""Block 5: embed every chunk and store the vector next to its text.

Reads `chunks`, finds the ones with no vector (or a stale one), encodes their `embed_text`
with the model in embed.py, and writes the vectors back with one bulk UPDATE.

A chunk needs (re-)embedding when any of these holds:
    - it has no vector yet (a new chunk, or its section was re-chunked: chunks.upsert
      deletes and re-inserts a section's rows, so they come back with embedding = NULL)
    - the sha256 of its current embed_text differs from the hash stored with the vector
    - the stored vector came from a different model than embed.MODEL_ID
Re-running when nothing changed therefore encodes nothing.

Documents are embedded WITHOUT the query instruction prefix (see embed.embed_documents).
"""

import hashlib
import logging

from pgvector.psycopg import register_vector

from filing_agent import embed

log = logging.getLogger(__name__)

SELECT_SQL = """
SELECT chunk_id, embed_text, embedding IS NULL, embed_hash, embed_model
FROM chunks
WHERE (%(ticker)s::text IS NULL OR ticker = %(ticker)s)
ORDER BY chunk_id
"""

UPDATE_SQL = """
UPDATE chunks SET embedding = %s, embed_model = %s, embed_hash = %s
WHERE chunk_id = %s
"""

SUMMARY_SQL = """
SELECT count(*) FILTER (WHERE embedding IS NOT NULL),
       count(*) FILTER (WHERE embedding IS NULL),
       min(vector_norm(embedding)),
       max(vector_norm(embedding))
FROM chunks
WHERE (%(ticker)s::text IS NULL OR ticker = %(ticker)s)
"""


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def find_stale(conn, ticker: str | None = None) -> list[tuple[str, str, str]]:
    """(chunk_id, embed_text, new_hash) for every chunk that needs a vector. Writes nothing."""
    rows = conn.execute(SELECT_SQL, {"ticker": ticker}).fetchall()
    todo = []
    for chunk_id, text, missing, old_hash, old_model in rows:
        h = text_hash(text)
        if missing or old_hash != h or old_model != embed.MODEL_ID:
            todo.append((chunk_id, text, h))
    return todo


def write_vectors(conn, todo: list[tuple[str, str, str]], vecs) -> None:
    """One UPDATE statement, many parameter sets. vecs[i] belongs to todo[i]."""
    if len(todo) != len(vecs):
        raise ValueError(f"{len(todo)} chunks but {len(vecs)} vectors")
    params = [(v, embed.MODEL_ID, h, chunk_id) for (chunk_id, _, h), v in zip(todo, vecs)]
    with conn.cursor() as cur:
        cur.executemany(UPDATE_SQL, params)


def summarize(conn, ticker: str | None = None) -> dict:
    """Read the stored vectors back from the database: counts and norm range."""
    embedded, missing, lo, hi = conn.execute(SUMMARY_SQL, {"ticker": ticker}).fetchone()
    return {"embedded": embedded, "missing": missing, "norm_min": lo, "norm_max": hi}


def load_embeddings(conn, ticker: str | None = None) -> dict:
    """Embed whatever needs it (one company, or everything when ticker is None)."""
    register_vector(conn)   # needs the vector extension, which chunks.create_schema creates
    with conn.transaction():          # read: commits now, so the connection is not held
        todo = find_stale(conn, ticker)   # open and idle while the model runs
    log.info("%s: %d chunks need embedding", ticker or "all", len(todo))

    if todo:
        vecs = embed.embed_documents([text for _, text, _ in todo])
        with conn.transaction():      # write: all-or-nothing
            write_vectors(conn, todo, vecs)

    with conn.transaction():
        result = summarize(conn, ticker)
    result["encoded"] = len(todo)
    return result

"""Block 4: turn every validated filing section into chunks and store them in Postgres.

The algorithm lives in chunking.py (pure functions). This module reads `filing_sections`
rows with status = 'ok', runs the chunker, builds the embedder-facing text, and writes
the `chunks` table. Nothing here talks to SEC: the sections are already in the database.

Each chunk row carries two texts, kept apart on purpose:
    text        exact slice of the filing, the citation. char_start/char_end index into
                html_to_txt(cached filing), exactly like filing_sections.
    embed_text  header line + the chunk without page furniture: what the embedder sees.
"""

import logging
from collections import Counter

from psycopg.rows import dict_row

from filing_agent.ingest import chunking

log = logging.getLogger(__name__)

FORM = "10-K"

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     text    PRIMARY KEY,   -- <accession>:<item>:<chunk_index>, stable across re-runs
    ticker       text    NOT NULL,
    cik          text    NOT NULL,
    fiscal_year  integer NOT NULL,      -- the company's own fy label
    form         text    NOT NULL,
    accession_no text    NOT NULL,      -- joins to financials.accession and filing_sections.accession
    item         text    NOT NULL,      -- '1A' or '7'
    chunk_index  integer NOT NULL,      -- position within (accession_no, item)
    char_start   integer NOT NULL,      -- offsets into html_to_txt(cached filing)
    char_end     integer NOT NULL,
    text         text    NOT NULL,      -- exact slice of the filing: what gets cited
    embed_text   text    NOT NULL,      -- header + content without page furniture: what gets embedded
    embed_tokens integer NOT NULL,      -- tokens of embed_text as the model sees them (special tokens included)
    has_table    boolean NOT NULL,
    embedding    vector(768),           -- bge-base-en-v1.5 document vector, L2-normalised; NULL = not embedded yet
    embed_model  text,                  -- which model made the vector
    embed_hash   text,                  -- sha256 of the embed_text that was embedded (staleness check)
    fts          tsvector GENERATED ALWAYS AS (to_tsvector('english', embed_text)) STORED,  -- keyword search; Postgres keeps it current
    UNIQUE (accession_no, item, chunk_index),
    FOREIGN KEY (cik, accession_no, item)
        REFERENCES filing_sections (cik, accession, item) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS chunks_ticker_year_item ON chunks (ticker, fiscal_year, item);
-- Cosine HNSW. Queries must order by `embedding <=> query` or Postgres silently ignores it.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_fts_gin ON chunks USING gin (fts);
"""

INSERT_SQL = """
INSERT INTO chunks (
    chunk_id, ticker, cik, fiscal_year, form, accession_no, item, chunk_index,
    char_start, char_end, text, embed_text, embed_tokens, has_table)
VALUES (
    %(chunk_id)s, %(ticker)s, %(cik)s, %(fiscal_year)s, %(form)s, %(accession_no)s, %(item)s,
    %(chunk_index)s, %(char_start)s, %(char_end)s, %(text)s, %(embed_text)s, %(embed_tokens)s,
    %(has_table)s)
"""

SELECT_SECTIONS_SQL = """
SELECT cik, ticker, fiscal_year, accession, item, char_start, text
FROM filing_sections
WHERE cik = %s AND status = 'ok'
ORDER BY fiscal_year, item
"""


def create_schema(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(SCHEMA_SQL)


def build_rows(section: dict) -> list[dict]:
    """Chunk one filing_sections row into chunks rows."""
    header = chunking.make_header(section["ticker"], section["fiscal_year"], section["item"], FORM)
    rows = []
    for i, c in enumerate(chunking.chunk_section(section["text"], section["char_start"])):
        embed_text = header + c.embed_body
        rows.append({
            "chunk_id": f"{section['accession']}:{section['item']}:{i:04d}",
            "ticker": section["ticker"],
            "cik": section["cik"],
            "fiscal_year": section["fiscal_year"],
            "form": FORM,
            "accession_no": section["accession"],
            "item": section["item"],
            "chunk_index": i,
            "char_start": c.char_start,
            "char_end": c.char_end,
            "text": c.text,
            "embed_text": embed_text,
            "embed_tokens": chunking.n_tokens(embed_text, special=True),
            "has_table": c.has_table,
        })
    return rows


def collect_chunk_rows(conn, cik: str) -> list[dict]:
    """Read one company's valid sections from the database and chunk them. Writes nothing."""
    with conn.cursor(row_factory=dict_row) as cur:
        sections = cur.execute(SELECT_SECTIONS_SQL, (cik,)).fetchall()
    rows = []
    for section in sections:
        rows += build_rows(section)
    return rows


def upsert(conn, rows: list[dict]) -> int:
    """Replace the stored chunks of every (accession, item) present in `rows`.

    Delete-then-insert, not ON CONFLICT: if a re-run produces fewer chunks than before,
    the old tail must not linger. Caller owns the transaction."""
    if not rows:
        return 0
    keys = {(r["cik"], r["accession_no"], r["item"]) for r in rows}
    with conn.cursor() as cur:
        for cik, accession, item in keys:
            cur.execute("DELETE FROM chunks WHERE cik = %s AND accession_no = %s AND item = %s",
                        (cik, accession, item))
        cur.executemany(INSERT_SQL, rows)
    return len(rows)


def summarize(ticker: str, rows: list[dict]) -> dict:
    over = sum(r["embed_tokens"] > chunking.MAX_EMBED_TOKENS for r in rows)
    if over:
        log.warning("%s: %d chunk(s) over %d tokens: the tail is invisible to the embedder",
                    ticker, over, chunking.MAX_EMBED_TOKENS)
    return {
        "ticker": ticker,
        "chunks": len(rows),
        "sections": len({(r["accession_no"], r["item"]) for r in rows}),
        "with_table": sum(r["has_table"] for r in rows),
        "over_limit": over,
    }


def load_chunks(cik, ticker: str, conn) -> dict:
    """Chunk and store every valid section of one company. Sections that failed Block 3
    validation are skipped, never chunked."""
    cik_padded = str(cik).zfill(10)
    with conn.transaction():  # commits the read now, so the write below is its own transaction
        rows = collect_chunk_rows(conn, cik_padded)
    with conn.transaction():  # all-or-nothing per company
        upsert(conn, rows)
    summary = summarize(ticker, rows)
    log.info("loaded chunks %s", summary)
    return summary


def chunks_per_section(rows: list[dict]) -> Counter:
    """The checkpoint count: chunks per (ticker, fiscal_year, item)."""
    return Counter((r["ticker"], r["fiscal_year"], r["item"]) for r in rows)

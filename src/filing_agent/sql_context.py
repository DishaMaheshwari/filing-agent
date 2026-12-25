"""What the model is told about the data, read from the database instead of typed by hand.

`get_context()` returns a `ViewContext`: the columns of v_metrics with their types and the
descriptions set by COMMENT ON, the tickers that are present (with everyday company names from
config.COMPANY_NAMES), and the fiscal years that are present. The prompt is built from it, so
when the view or the data changes the prompt follows without anyone editing text.

It connects as the read-only role (config.READONLY_DATABASE_URL), like all model-facing SQL.
The result is cached for the life of the process; call `get_context.cache_clear()` after
re-ingesting data into a process that is already running.

A database that cannot be read raises `sql_gen.ProviderError`: that is an environment problem,
not something the model did.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import psycopg

from filing_agent import config
from filing_agent.sql_gen import ProviderError

VIEW = "v_metrics"

_COLUMNS_SQL = """
SELECT a.attname, format_type(a.atttypid, a.atttypmod), coalesce(col_description(a.attrelid, a.attnum), '')
FROM pg_attribute a
WHERE a.attrelid = 'v_metrics'::regclass AND a.attnum > 0 AND NOT a.attisdropped
ORDER BY a.attnum
"""

@dataclass(frozen=True)
class Column:
    name: str
    type: str
    description: str


@dataclass(frozen=True)
class ViewContext:
    columns: tuple[Column, ...]
    companies: tuple[tuple[str, str], ...]   # (ticker, everyday name) sorted by ticker; name "" if unknown
    fiscal_years: tuple[int, ...]            # every fiscal year with data, ascending

    @property
    def tickers(self) -> tuple[str, ...]:
        return tuple(ticker for ticker, _ in self.companies)

def load_context(url: str | None = None) -> ViewContext:
    """Read the context from the database now (no cache)."""
    try:
        with psycopg.connect(url or config.READONLY_DATABASE_URL, connect_timeout=5) as conn:
            conn.read_only = True
            columns = conn.execute(_COLUMNS_SQL).fetchall()
            tickers = [r[0] for r in conn.execute(f"SELECT DISTINCT ticker FROM {VIEW} ORDER BY 1")]
            years = [r[0] for r in conn.execute(f"SELECT DISTINCT fiscal_year FROM {VIEW} ORDER BY 1")]
    except psycopg.Error as exc:
        detail = (exc.diag.message_primary or str(exc)).strip().splitlines()[0]
        raise ProviderError(
            f"could not read the {VIEW} context from the database ({detail}); "
            "is Postgres up, and has scripts/setup_readonly_role.py been run?"
        ) from exc
    if not columns or not tickers or not years:
        raise ProviderError(f"{VIEW} has no columns or no rows; run the financials ingest first")
    return ViewContext(
        columns=tuple(Column(name, type_, description) for name, type_, description in columns),
        companies=tuple((t, config.COMPANY_NAMES.get(t, "")) for t in tickers),
        fiscal_years=tuple(years),
    )

@functools.lru_cache(maxsize=1)
def get_context() -> ViewContext:
    """The context, read once per process."""
    return load_context()
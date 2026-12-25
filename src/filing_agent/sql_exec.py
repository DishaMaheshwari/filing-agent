"""Layers 4 and 5: run a guarded query as the read-only role, under a time limit.

`execute(guarded)` takes only a `GuardedSql`, so unchecked text cannot be passed by accident.
`run_question_sql(sql)` is the usual entry point: guard, then execute.

Every query gets its own connection, runs inside a READ ONLY transaction with a statement
timeout, and the transaction is always rolled back, never committed. A client-side watchdog
cancels the query a second after the database timeout should have, because a query that
changes `statement_timeout` for itself (set_config, or a second statement) would otherwise
switch the database timeout off. The guard refuses those, but this layer should not depend on it.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import psycopg
from psycopg import errors
from psycopg import sql as pgsql

from filing_agent import config
from filing_agent.sql_guard import GuardedSql, validate_sql

DEFAULT_TIMEOUT_MS = 5000
WATCHDOG_GRACE_S = 1.0


class SqlExecError(Exception):
    """Base class for execution failures."""


class DatabaseUnavailable(SqlExecError):
    """Could not connect (database down, wrong role or password). An environment problem."""


class QueryTimeout(SqlExecError):
    """The query ran longer than the time limit and was cancelled."""


class QueryFailed(SqlExecError):
    """Postgres refused or failed the query: bad column, permission denied, and so on."""


@dataclass(frozen=True)
class QueryResult:
    columns: list[str]
    rows: list[tuple]
    limit: int          # the LIMIT that was in force
    truncated: bool     # True when the row count reached the limit, so there may be more rows


def run_question_sql(sql: str, *, timeout_ms: int = DEFAULT_TIMEOUT_MS) -> QueryResult:
    """Guard `sql` (raises sql_guard.UnsafeSql) and run it as the read-only role."""
    return execute(validate_sql(sql), timeout_ms=timeout_ms)


def execute(guarded: GuardedSql, *, timeout_ms: int = DEFAULT_TIMEOUT_MS) -> QueryResult:
    columns, rows = _run(guarded.sql, timeout_ms=timeout_ms)
    return QueryResult(columns=columns, rows=rows, limit=guarded.limit, truncated=len(rows) >= guarded.limit)


def _run(sql_text: str, *, timeout_ms: int, url: str | None = None) -> tuple[list[str], list[tuple]]:
    """Run `sql_text` exactly as given. Private on purpose: the tests call it with unchecked
    SQL to prove the database itself refuses it."""
    try:
        conn = psycopg.connect(url or config.READONLY_DATABASE_URL, connect_timeout=5)
    except psycopg.OperationalError as exc:
        raise DatabaseUnavailable(str(exc).strip().splitlines()[0]) from exc

    watchdog = threading.Timer(timeout_ms / 1000 + WATCHDOG_GRACE_S, conn.cancel)
    watchdog.daemon = True
    try:
        conn.read_only = True                       # BEGIN READ ONLY
        watchdog.start()
        with conn.cursor() as cur:
            cur.execute(pgsql.SQL("SET LOCAL statement_timeout = {}").format(pgsql.Literal(int(timeout_ms))))
            cur.execute(sql_text)
            if cur.description is None:
                raise QueryFailed("the statement returned no result set")
            return [col.name for col in cur.description], cur.fetchall()
    except errors.QueryCanceled as exc:
        raise QueryTimeout(f"query cancelled after about {timeout_ms} ms") from exc
    except psycopg.Error as exc:
        message = exc.diag.message_primary or str(exc)
        raise QueryFailed(message.strip().splitlines()[0]) from exc
    finally:
        watchdog.cancel()
        try:
            conn.rollback()                         # never commit: nothing here may persist
        finally:
            conn.close()
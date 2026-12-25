"""Create (or repair) the read-only database role that all model-written SQL runs as.

This is the real guarantee behind the SQL guard. The guard (sql_guard) can have bugs; the role
cannot do anything it was not granted: SELECT on v_metrics, and nothing else. A view runs with
its owner's rights, so the role can read v_metrics without any access to the tables under it.

Run it with a superuser connection, after financials.create_schema() has made the view.
Safe to run again: it also takes back anything extra the role may have been given.
"""

from __future__ import annotations
from urllib.parse import unquote, urlparse

from psycopg import sql

from filing_agent import config

# Second locks. The privileges are what protect; these catch mistakes (a temp table, a runaway
# query). Any user can change them for their own session, so they are not the guarantee.
ROLE_SETTINGS = {"default_transaction_read_only": "on", "statement_timeout": "5s"}

def setup_readonly_role(conn) -> None:
    """Create or update the role named in config. The caller commits. """
    url = urlparse(config.READONLY_DATABASE_URL)
    user, password = unquote(url.username or ""), unquote(url.password or "")
    if user != config.READONLY_ROLE:
        raise ValueError(f"READONLY_DATABASE_URL must login as {config.READONLY_ROLE!r}, not {user!r}")
    if not password:
        raise ValueError("READONLY_DATABASE_URL must include a password")
    
    role = sql.Identifier(user)
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass('v_metrics')")
        if cur.fetchone()[0] is None:
            raise RuntimeError("v_metrics does not exist yet; run financials.create_schema first")
        cur.execute("SELECT current_database()")
        database = sql.Identifier(cur.fetchone()[0])
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (user,))
        verb = "ALTER" if cur.fetchone() else "CREATE"

        cur.execute(
            sql.SQL("{} ROLE {} LOGIN PASSWORD {} NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION").format(
                sql.SQL(verb), role, sql.Literal(password)))
        for name, value in ROLE_SETTINGS.items():
            cur.execute(sql.SQL("ALTER ROLE {} SET {} = {}").format(role, sql.Identifier(name), sql.Literal(value)))

        cur.execute(sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {}").format(role))   # includes views
        cur.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(database, role))
        cur.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(role))
        cur.execute(sql.SQL("GRANT SELECT ON v_metrics TO {}").format(role))
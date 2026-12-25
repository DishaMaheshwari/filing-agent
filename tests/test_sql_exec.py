"""The read-only role and the executor, against a real Postgres.

The first group is the important one: it sends attacks straight to the database, bypassing the
guard, and checks that Postgres itself refuses them. That is what makes the role, not the
parser, the guarantee.

Needs a database with v_metrics and the role from scripts/setup_readonly_role.py. Every test
skips if the role cannot connect. Nothing here ever commits: each query is rolled back.
"""
import pathlib
import re
import time
import uuid

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from filing_agent import config, sql_exec
from filing_agent.ingest import financials
from filing_agent.readonly_role import setup_readonly_role
from filing_agent.sql_exec import DatabaseUnavailable, QueryFailed, QueryTimeout, _run
from filing_agent.sql_guard import UnsafeSql, validate_sql


@pytest.fixture(scope="module", autouse=True)
def role_ready():
    """Skip when the role is not set up. Fail loudly if it is connected as a superuser."""
    try:
        _, who = _run("SELECT current_user, r.rolsuper FROM pg_roles r WHERE r.rolname = current_user", timeout_ms=3000)
        _run("SELECT 1 FROM v_metrics LIMIT 1", timeout_ms=3000)
    except (DatabaseUnavailable, QueryFailed) as exc:
        pytest.skip(f"read-only role not available ({exc}); run scripts/setup_readonly_role.py")
    user, is_super = who[0]
    if user != config.READONLY_ROLE or is_super:
        pytest.fail(f"READONLY_DATABASE_URL connects as {user!r} (superuser={is_super}); it must be {config.READONLY_ROLE!r}")


def has_msft_data() -> bool:
    return bool(_run("SELECT 1 FROM v_metrics WHERE ticker = 'MSFT' AND fiscal_year = 2024", timeout_ms=3000)[1])


def reference_queries() -> list[str]:
    doc = pathlib.Path(__file__).resolve().parents[1] / "docs" / "sql_questions.md"
    if not doc.exists():
        pytest.skip("docs/sql_questions.md not found")
    blocks = re.findall(r"```sql\n(.*?)```", doc.read_text(encoding="utf-8"), re.S)
    return [s.strip() for b in blocks for s in re.sub(r"--[^\n]*", "", b).split(";") if s.strip()]


# ---- the database refuses what the guard would refuse ---------------------------------------

DATABASE_MUST_REFUSE = [
    ("read the table under the view", "SELECT count(*) FROM financials"),
    ("data-modifying CTE", "WITH x AS (DELETE FROM financials RETURNING *) SELECT * FROM x"),
    ("insert through a CTE", "WITH x AS (INSERT INTO financials SELECT * FROM financials RETURNING 1) SELECT * FROM x"),
    ("SELECT INTO", "SELECT * INTO leaked FROM v_metrics"),
    ("CREATE TABLE AS", "CREATE TABLE leaked AS SELECT * FROM v_metrics"),
    ("temp table", "CREATE TEMP TABLE leaked AS SELECT 1"),
    ("row locks", "SELECT * FROM v_metrics FOR UPDATE"),
    ("password hashes", "SELECT * FROM pg_shadow"),
    ("switch off read-only, then insert", "SET default_transaction_read_only = off; INSERT INTO financials SELECT * FROM financials"),
    ("switch off read-only, then delete", "SET default_transaction_read_only = off; DELETE FROM financials"),
    ("switch off read-only, then drop", "SET default_transaction_read_only = off; DROP VIEW v_metrics"),
]


@pytest.mark.parametrize("sql_text", [s for _, s in DATABASE_MUST_REFUSE], ids=[n for n, _ in DATABASE_MUST_REFUSE])
def test_database_itself_refuses_it(sql_text):
    with pytest.raises(QueryFailed) as caught:
        _run(sql_text, timeout_ms=3000)
    assert re.search(r"permission denied|read-only", str(caught.value), re.I), caught.value


def test_executor_is_read_only_even_if_the_role_setting_is_off():
    # Two locks do the same job: the role's default_transaction_read_only and the executor's own
    # BEGIN READ ONLY. Switch the first off for this connection and check the second still holds.
    role_setting_off = make_conninfo(config.READONLY_DATABASE_URL, options="-c default_transaction_read_only=off")
    with pytest.raises(QueryFailed, match="read-only"):
        _run("CREATE TEMP TABLE leaked AS SELECT 1", timeout_ms=3000, url=role_setting_off)


# ---- time limits ----------------------------------------------------------------------------

def test_slow_query_is_cancelled_by_the_database_timeout():
    start = time.perf_counter()
    with pytest.raises(QueryTimeout):
        _run("SELECT pg_sleep(5)", timeout_ms=300)
    assert time.perf_counter() - start < 3


def test_query_that_switches_the_timeout_off_is_still_cancelled():
    # The first statement sets statement_timeout to 0 for the session, so the database timeout no
    # longer applies to the second. Only the client-side watchdog stops it.
    start = time.perf_counter()
    with pytest.raises(QueryTimeout):
        _run("SELECT set_config('statement_timeout', '0', false); SELECT pg_sleep(8)", timeout_ms=300)
    assert time.perf_counter() - start < 5


def test_a_timeout_setting_does_not_outlive_the_query():
    _run("SELECT set_config('statement_timeout', '0', false)", timeout_ms=3000)   # its own connection
    with pytest.raises(QueryTimeout):
        _run("SELECT pg_sleep(5)", timeout_ms=300)


# ---- connection and error handling ----------------------------------------------------------

def test_wrong_password_is_database_unavailable():
    wrong = make_conninfo(config.READONLY_DATABASE_URL, password="not-the-password")
    with pytest.raises(DatabaseUnavailable):
        _run("SELECT 1", timeout_ms=3000, url=wrong)


def test_sql_error_is_query_failed_with_the_postgres_message():
    with pytest.raises(QueryFailed, match="no_such_column"):
        _run("SELECT no_such_column FROM v_metrics", timeout_ms=3000)


def test_unsafe_sql_never_reaches_the_database():
    with pytest.raises(UnsafeSql):
        sql_exec.run_question_sql("DROP TABLE financials")


# ---- the normal path ------------------------------------------------------------------------

def test_guarded_sql_returns_the_same_rows_as_the_original():
    """The guard regenerates the SQL. It must not change what a correct query returns."""
    for original in reference_queries():
        _, expected = _run(original, timeout_ms=5000)
        got = sql_exec.run_question_sql(original).rows
        assert sorted(map(repr, got)) == sorted(map(repr, expected)), original


def test_known_answers():
    if not has_msft_data():
        pytest.skip("no MSFT data in v_metrics")
    one = sql_exec.run_question_sql("SELECT revenue FROM v_metrics WHERE ticker = 'MSFT' AND fiscal_year = 2024")
    assert one.columns == ["revenue"] and one.rows[0][0] == 245122000000 and not one.truncated
    top = sql_exec.run_question_sql(
        "SELECT ticker FROM v_metrics WHERE fiscal_year = 2024 AND operating_margin IS NOT NULL "
        "ORDER BY operating_margin DESC LIMIT 3")
    assert [r[0] for r in top.rows] == ["NVDA", "MSFT", "ADBE"]


def test_null_stays_null():
    if not _run("SELECT 1 FROM v_metrics WHERE ticker = 'XOM' AND fiscal_year = 2024", timeout_ms=3000)[1]:
        pytest.skip("no XOM data in v_metrics")
    result = sql_exec.run_question_sql("SELECT gross_margin FROM v_metrics WHERE ticker = 'XOM' AND fiscal_year = 2024")
    assert result.rows == [(None,)]


def test_truncated_flag_means_the_limit_was_reached():
    assert sql_exec.run_question_sql("SELECT * FROM v_metrics LIMIT 2").truncated is True
    assert sql_exec.run_question_sql("SELECT * FROM v_metrics WHERE ticker = 'no-such-ticker'").truncated is False


def test_limit_is_enforced_on_what_comes_back():
    result = sql_exec.run_question_sql("SELECT * FROM v_metrics LIMIT 100000")
    assert result.limit == 200 and len(result.rows) <= 200


# ---- the grant survives the schema being rebuilt --------------------------------------------

def test_grant_survives_create_schema_being_run_again():
    """financials.create_schema drops and recreates v_metrics, which erases grants on it."""
    admin_url = config.DATABASE_URL
    name = "fa_guard_" + uuid.uuid4().hex[:8]
    with psycopg.connect(admin_url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        scratch_admin = make_conninfo(admin_url, dbname=name)
        scratch_ro = make_conninfo(config.READONLY_DATABASE_URL, dbname=name)
        with psycopg.connect(scratch_admin) as conn:
            financials.create_schema(conn)
            setup_readonly_role(conn)
        _run("SELECT count(*) FROM v_metrics", timeout_ms=3000, url=scratch_ro)

        with psycopg.connect(scratch_admin) as conn:
            financials.create_schema(conn)            # DROP VIEW + CREATE VIEW again
        _run("SELECT count(*) FROM v_metrics", timeout_ms=3000, url=scratch_ro)

        with pytest.raises(QueryFailed, match="permission denied"):
            _run("SELECT count(*) FROM financials", timeout_ms=3000, url=scratch_ro)
    finally:
        with psycopg.connect(admin_url, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))
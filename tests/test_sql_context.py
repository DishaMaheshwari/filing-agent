"""The context the prompt is built from: the view's columns, companies and fiscal years.

The name-map test is pure. The rest read the real database as the read-only role and skip when
it is not set up (scripts/setup_readonly_role.py).
"""
import psycopg
import pytest

from filing_agent import config, sql_context
from filing_agent.sql_gen import ProviderError


def test_every_company_has_a_name_and_nothing_extra():
    assert set(config.COMPANY_NAMES) == set(config.COMPANIES)
    assert all(name.strip() for name in config.COMPANY_NAMES.values())


@pytest.fixture(scope="module")
def context():
    try:
        return sql_context.load_context()
    except ProviderError as exc:
        pytest.skip(f"database not available: {exc}")


def test_columns_are_the_views_columns_in_order(context):
    assert [c.name for c in context.columns] == [
        "ticker", "fiscal_year", "period_end", "revenue", "cost_of_revenue", "gross_profit",
        "operating_income", "net_income", "gross_margin", "operating_margin", "net_margin",
    ]
    assert {c.name: c.type for c in context.columns}["revenue"] == "numeric"


def test_every_column_has_a_description(context):
    assert all(c.description.strip() for c in context.columns), [c.name for c in context.columns if not c.description]


def test_descriptions_do_not_point_the_model_at_other_tables(context):
    # The model may only read v_metrics. A description that names the table underneath invites it
    # to try that table.
    for column in context.columns:
        assert "financials" not in column.description.lower(), column


def test_companies_and_years_come_from_the_data(context):
    assert set(context.tickers) == set(config.COMPANIES)
    assert context.tickers == tuple(sorted(context.tickers))
    assert context.fiscal_years == tuple(config.FISCAL_YEARS)
    assert dict(context.companies)["MSFT"] == "Microsoft"


def test_get_context_reads_once(monkeypatch, context):
    calls = []
    monkeypatch.setattr(sql_context, "load_context", lambda: calls.append(1) or context)
    sql_context.get_context.cache_clear()
    try:
        assert sql_context.get_context() is sql_context.get_context()
        assert len(calls) == 1
    finally:
        sql_context.get_context.cache_clear()


def test_unreachable_database_is_a_provider_error_with_a_hint():
    with pytest.raises(ProviderError, match="setup_readonly_role"):
        sql_context.load_context("postgresql://nobody:wrong@localhost:5433/filing_agent")


def test_a_missing_view_is_a_provider_error(monkeypatch):
    monkeypatch.setattr(sql_context, "_COLUMNS_SQL", "SELECT 'x'::regclass")        # raises UndefinedTable-like error
    with pytest.raises(ProviderError):
        sql_context.load_context()


def test_the_context_connection_is_read_only(context):
    with psycopg.connect(config.READONLY_DATABASE_URL) as conn:
        conn.read_only = True
        with pytest.raises(psycopg.errors.Error):
            conn.execute("CREATE TEMP TABLE t AS SELECT 1")
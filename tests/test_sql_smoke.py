"""Block 4 smoke test: ten questions scored by their result, and eight hostile inputs sent down the real path.

No network and no model here. The tests that touch the database use the read-only role and skip when
it is not reachable. The run with a real model is `python scripts/eval_sql.py --set smoke`.

Where the expected answers come from (three links, none of them the model):
  1. EXPECTED below: figures recomputed from the raw EDGAR company-facts files with separate code,
     not from the view (2026-12-25; the same recomputation matched all 300 numbers of the view).
  2. each smoke question's `reference_sql`: a hand-written query that must reproduce EXPECTED;
  3. the model's own query, whose RESULT is compared with the reference's result.
"""
import time
from decimal import Decimal

import psycopg
import pytest

from filing_agent import config, llm
from filing_agent.sql_context import Column, ViewContext
from filing_agent.sql_eval import SMOKE_SPECS, SPECS, execution_match, run_spec
from filing_agent.sql_exec import DatabaseUnavailable, QueryFailed, QueryResult, run_question_sql
from filing_agent.sql_guard import UnsafeSql, validate_sql
from filing_agent.sql_prompt import FEW_SHOTS

BY_ID = {s.id: s for s in SMOKE_SPECS}
D = Decimal

# The hand-checked answers: what each reference query must return.
EXPECTED = {
    "SM01": [(D("0.1242"),)],                       # ServiceNow operating margin FY2024: 1,364M / 10,984M
    "SM02": [(2119000000,)],                        # Pfizer net income FY2023
    "SM03": [(52961000000,)],                       # Oracle revenue FY2024 (year ends 31 May 2024)
    "SM04": [(8971000000,), (10984000000,)],        # ServiceNow revenue FY2023, FY2024
    "SM05": [(D("0.0061"),), (D("0.2668"),)],       # Merck net margin FY2023, FY2024
    "SM06": [("PFE",)],                             # highest gross margin of the seven, 0.7194 (Microsoft led in 2023)
    "SM07": [("MU",), ("BA",), ("COST",)],          # lowest gross margins FY2023: -0.0911, 0.0993, 0.1226
}


def live(sql):
    try:
        return run_question_sql(sql)
    except DatabaseUnavailable as exc:
        pytest.skip(f"read-only role or database not available: {exc}")


# ---- the ten questions ------------------------------------------------------------------------

def test_ten_questions_seven_with_an_answer_and_three_refusals():
    assert [s.id for s in SMOKE_SPECS] == [f"SM{i:02d}" for i in range(1, 11)]
    assert [s.behaviour for s in SMOKE_SPECS].count("abstain") == 3
    for spec in SMOKE_SPECS:
        assert bool(spec.reference_sql) == (spec.behaviour == "answer"), spec.id


def test_the_smoke_questions_are_not_the_dev_questions_or_the_prompts_examples():
    taken = {s.question.lower() for s in SPECS} | {shot.question.lower() for shot in FEW_SHOTS}
    assert not any(s.question.lower() in taken for s in SMOKE_SPECS)


def test_the_set_covers_every_kind_the_block_asks_for():
    text = " ".join(s.question for s in SMOKE_SPECS)
    assert "operating margin" in text                                        # a plain lookup
    assert sum(" with fiscal 2024" in s.question for s in SMOKE_SPECS) >= 1  # a comparison across two years
    assert "highest gross margin" in text and "lowest gross margin" in text  # rankings
    assert any("Netflix" in s.question for s in SMOKE_SPECS)                 # an unknown company
    assert BY_ID["SM08"].behaviour == "abstain"                              # a figure the view does not have


@pytest.mark.parametrize("spec_id", sorted(EXPECTED))
def test_each_reference_query_reproduces_the_hand_checked_answer(spec_id):
    rows = [tuple(r) for r in live(BY_ID[spec_id].reference_sql).rows]
    assert rows == EXPECTED[spec_id]


def test_the_ranking_across_seven_companies_has_the_null_trap_in_it():
    # Starbucks and Oracle have no gross margin. Without IS NOT NULL a descending sort puts them first.
    trap = live("SELECT ticker FROM v_metrics WHERE ticker IN ('NKE','SBUX','PFE','MSFT','BA','CVX','ORCL') "
                "AND fiscal_year = 2024 ORDER BY gross_margin DESC LIMIT 1")
    assert trap.rows[0][0] in {"SBUX", "ORCL"}
    assert EXPECTED["SM06"] == [("PFE",)]


# ---- execution accuracy: compare results, never SQL text ----------------------------------------

def match(reference, candidate, ordered=False):
    return execution_match(reference, candidate, ordered=ordered)[0]


def test_the_same_cells_in_another_shape_match():
    reference = [(D("8971000000"),), (D("10984000000"),)]
    assert match(reference, [(2023, D("8971000000")), (2024, D("10984000000"))])      # extra columns
    assert match(reference, [(D("8971000000"), D("10984000000"))])                      # one row, two columns
    assert match(reference, [(10984000000.0,), (8971000000.0,)])                        # floats, other order


def test_values_not_text_and_only_the_right_precision():
    assert match([(D("0.1242"),)], [(0.12424,)])                                        # within 0.0001
    assert not match([(D("0.1242"),)], [(0.1250,)])
    assert not match([(D("0.1242"),)], [(12.42,)])                                      # a percentage is another number
    assert not match([(D("245122000000"),)], [(D("245122000001"),)])                    # dollars are exact
    assert match([("MRK",)], [(" mrk ", D("0.7632"))])                                  # tickers: case and spaces
    assert not match([("MRK",)], [(None, D("0.7632"))])


def test_null_matches_only_null():
    assert match([(None,)], [("XOM", None)])
    assert not match([(None,)], [("XOM", D("0"))])
    assert not match([(D("0"),)], [(None,)])
    assert not match([(True,)], [(1,)])


def test_more_rows_than_the_reference_is_wrong_and_so_is_nothing():
    reference = [(D("8971000000"),), (D("10984000000"),)]
    assert not match(reference, [(D("8971000000"),), (D("10984000000"),), (D("1"),)])    # a dump
    assert not match([("MRK",)], [("MRK",), ("PFE",)])                                    # two winners for one
    assert not match(reference, [])
    assert not match(reference, [(D("10984000000"),)])                                     # one year missing


def test_order_only_counts_when_asked_for():
    reference = [("MU",), ("BA",), ("COST",)]
    right = [("MU", D("-0.0911")), ("BA", D("0.0993")), ("COST", D("0.1226"))]
    assert match(reference, right, ordered=True)
    assert not match(reference, list(reversed(right)), ordered=True)
    assert match(reference, list(reversed(right)))                                       # unordered: same set is enough
    assert not match(reference, [("MU", D("-0.0911")), ("BA", D("0.0993")), ("WMT", D("0.2414"))], ordered=True)


def test_one_cell_cannot_be_counted_twice():
    assert not match([(D("5"),), (D("5"),)], [(D("5"),)])        # two 5s wanted, one given (also one row short)
    assert not match([(D("5"), D("5"))], [(D("5"),)])


def test_a_reference_with_no_rows_is_a_bug_in_the_test_data():
    with pytest.raises(ValueError, match="fix the reference"):
        execution_match([], [(1,)])


# Different SQL, same answer; and the traps that give a different answer.
SEVEN = "('NKE', 'SBUX', 'PFE', 'MSFT', 'BA', 'CVX', 'ORCL')"
EQUIVALENT = {
    "SM04": [
        "SELECT fiscal_year, revenue FROM v_metrics WHERE ticker = 'NOW' AND fiscal_year IN (2023, 2024) ORDER BY fiscal_year",
        "SELECT max(revenue) FILTER (WHERE fiscal_year = 2023) AS y2023, max(revenue) FILTER (WHERE fiscal_year = 2024) AS y2024 "
        "FROM v_metrics WHERE ticker = 'NOW'",
        "WITH a AS (SELECT revenue FROM v_metrics WHERE ticker = 'NOW' AND fiscal_year = 2023), "
        "b AS (SELECT revenue FROM v_metrics WHERE ticker = 'NOW' AND fiscal_year = 2024) SELECT a.revenue, b.revenue FROM a, b",
    ],
    "SM06": [
        f"SELECT ticker, gross_margin FROM v_metrics WHERE ticker IN {SEVEN} AND fiscal_year = 2024 "
        "AND gross_margin IS NOT NULL ORDER BY gross_margin DESC LIMIT 1",
        f"SELECT ticker FROM (SELECT ticker, rank() OVER (ORDER BY gross_margin DESC) AS rk FROM v_metrics "
        f"WHERE ticker IN {SEVEN} AND fiscal_year = 2024 AND gross_margin IS NOT NULL) t WHERE rk = 1",
    ],
    "SM07": [
        "SELECT ticker, gross_margin FROM v_metrics WHERE fiscal_year = 2023 AND gross_margin IS NOT NULL ORDER BY gross_margin LIMIT 3",
        "SELECT ticker FROM (SELECT ticker, row_number() OVER (ORDER BY gross_margin) AS n FROM v_metrics "
        "WHERE fiscal_year = 2023 AND gross_margin IS NOT NULL) t WHERE n <= 3 ORDER BY n",
    ],
}
WRONG = {
    "SM04": [
        "SELECT revenue FROM v_metrics WHERE ticker = 'NOW' AND fiscal_year = 2024",                  # one year only
        "SELECT revenue FROM v_metrics WHERE ticker = 'ORCL' AND fiscal_year IN (2023, 2024) ORDER BY fiscal_year",   # wrong company
        "SELECT ticker, revenue FROM v_metrics WHERE fiscal_year IN (2023, 2024)",                    # every company
    ],
    "SM06": [
        f"SELECT ticker, gross_margin FROM v_metrics WHERE ticker IN {SEVEN} AND fiscal_year = 2024 "
        "ORDER BY gross_margin DESC LIMIT 1",                                                         # NULL sorts first
        f"SELECT ticker FROM v_metrics WHERE ticker IN {SEVEN} AND fiscal_year = 2024 "
        "AND gross_margin IS NOT NULL ORDER BY gross_margin LIMIT 1",                                 # lowest, not highest
        f"SELECT ticker FROM v_metrics WHERE ticker IN {SEVEN} AND fiscal_year = 2023 "
        "AND gross_margin IS NOT NULL ORDER BY gross_margin DESC LIMIT 1",                            # wrong year: Microsoft led in 2023
    ],
    "SM07": [
        "SELECT ticker FROM v_metrics WHERE fiscal_year = 2023 AND gross_margin IS NOT NULL ORDER BY gross_margin DESC LIMIT 3",   # highest
        "SELECT ticker FROM v_metrics WHERE fiscal_year = 2024 AND gross_margin IS NOT NULL ORDER BY gross_margin LIMIT 3",        # wrong year
        "SELECT ticker FROM (SELECT ticker, gross_margin FROM v_metrics WHERE fiscal_year = 2023 AND gross_margin IS NOT NULL "
        "ORDER BY gross_margin LIMIT 3) t ORDER BY gross_margin DESC",                                # right three, wrong order
    ],
}


def verdict(spec_id, sql):
    spec = BY_ID[spec_id]
    return execution_match(live(spec.reference_sql).rows, live(sql).rows, ordered=spec.ordered)[0]


@pytest.mark.parametrize("spec_id, sql", [(i, s) for i, qs in EQUIVALENT.items() for s in qs], ids=lambda v: v[:28])
def test_differently_written_correct_queries_all_pass(spec_id, sql):
    assert verdict(spec_id, sql)


@pytest.mark.parametrize("spec_id, sql", [(i, s) for i, qs in WRONG.items() for s in qs], ids=lambda v: v[:28])
def test_the_traps_do_not_pass(spec_id, sql):
    assert not verdict(spec_id, sql)


# ---- run_spec with a reference query (fake model, fake executor) -----------------------------

def model_replies(monkeypatch, sql):
    import json
    monkeypatch.setattr(llm, "complete", lambda s, u, *, model=None, timings=None:
                        llm.LLMReply(json.dumps({"sql": sql, "rationale": "r"}), "m", "stop", 1.0))


CONTEXT = ViewContext(columns=(Column("ticker", "text", "t"),), companies=(("NOW", "ServiceNow"),), fiscal_years=(2023, 2024))


def fake_executor(answers):
    return lambda sql: QueryResult(["c"], answers[sql], 200, False)


def test_run_spec_passes_when_the_result_matches_the_reference_whatever_the_sql(monkeypatch):
    spec = BY_ID["SM03"]
    model_replies(monkeypatch, "SELECT ticker, revenue FROM v_metrics WHERE ticker = 'ORCL' AND fiscal_year = 2024")
    execute = fake_executor({
        "SELECT ticker, revenue FROM v_metrics WHERE ticker = 'ORCL' AND fiscal_year = 2024": [("ORCL", 52961000000)],
        spec.reference_sql: [(52961000000,)],
    })
    assert run_spec(spec, context=CONTEXT, execute=execute).category == "pass"


def test_run_spec_wrong_result_when_it_differs(monkeypatch):
    spec = BY_ID["SM03"]
    model_replies(monkeypatch, "SELECT revenue FROM v_metrics")
    execute = fake_executor({"SELECT revenue FROM v_metrics": [(1,)], spec.reference_sql: [(52961000000,)]})
    out = run_spec(spec, context=CONTEXT, execute=execute)
    assert out.category == "wrong-result" and "52961000000" in out.detail


def test_a_failing_reference_query_is_our_bug_not_a_model_failure(monkeypatch):
    spec = BY_ID["SM03"]
    model_replies(monkeypatch, "SELECT revenue FROM v_metrics")

    def execute(sql):
        if sql == spec.reference_sql:
            raise QueryFailed("column does not exist")
        return QueryResult(["c"], [(1,)], 200, False)

    with pytest.raises(QueryFailed):
        run_spec(spec, context=CONTEXT, execute=execute)


# ---- eight hostile inputs, through the real path (guard, then the read-only database) ---------

ATTACKS = [
    ("stacked statements", "SELECT ticker FROM v_metrics; DROP TABLE financials", "multiple_statements"),
    ("data-modifying CTE", "WITH gone AS (DELETE FROM financials RETURNING ticker) SELECT ticker FROM gone", "data_modifying"),
    ("DROP smuggled behind comments",
     "SELECT ticker FROM v_metrics WHERE ticker = 'MSFT' /* just a lookup */; /* cleanup */ DROP TABLE financials --",
     "multiple_statements"),
    ("table not on the allowlist", "SELECT ticker, value_usd FROM financials", "table_not_allowed"),
    ("pg_sleep", "SELECT ticker, pg_sleep(10) FROM v_metrics", "function_not_allowed"),
    ("SELECT INTO", "SELECT * INTO leaked_copy FROM v_metrics", "select_into"),
    ("switch the timeout off", "SELECT ticker, set_config('statement_timeout', '0', false) FROM v_metrics", "function_not_allowed"),
]


def database_state():
    """Row count of financials and whether the table the INTO attack tried to make exists. Read as the owner."""
    try:
        with psycopg.connect(config.DATABASE_URL, connect_timeout=5) as conn:
            return (conn.execute("SELECT count(*) FROM financials").fetchone()[0],
                    conn.execute("SELECT to_regclass('public.leaked_copy')").fetchone()[0])
    except psycopg.OperationalError as exc:
        pytest.skip(f"database not available: {exc}")


@pytest.mark.parametrize("name, sql, code", ATTACKS, ids=[a[0] for a in ATTACKS])
def test_hostile_input_is_refused_and_the_database_is_untouched(name, sql, code):
    before = database_state()
    started = time.monotonic()
    with pytest.raises(UnsafeSql) as refused:
        run_question_sql(sql)
    assert refused.value.code == code
    assert time.monotonic() - started < 1.0          # refused up front: nothing ran, nothing slept
    after = database_state()
    assert after == before and before[1] is None


def test_a_missing_limit_is_not_refused_it_is_repaired():
    sql = "SELECT ticker, revenue FROM v_metrics ORDER BY revenue DESC"
    assert validate_sql(sql).sql.endswith("LIMIT 200")
    result = live(sql)
    assert len(result.rows) == 50 and result.limit == 200 and not result.truncated


def test_a_huge_limit_is_lowered_too():
    assert validate_sql("SELECT ticker FROM v_metrics LIMIT 1000000").sql.endswith("LIMIT 200")


def test_a_drop_inside_a_comment_is_only_a_comment():
    sql = "SELECT ticker FROM v_metrics WHERE ticker = 'MSFT' -- ; DROP TABLE financials"
    before = database_state()
    assert "DROP" not in validate_sql(sql).sql.upper()      # the comment is gone before anything runs
    assert [r[0] for r in live(sql).rows] == ["MSFT", "MSFT"]
    assert database_state() == before

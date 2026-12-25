"""The scorer for the dev questions: is it faithful to docs/sql_questions.md, and does it catch the traps?

Most tests use hand-made result rows. Two groups use the real view and skip without a database:
the reference queries in the doc must all score `pass`, and the documented wrong answers must not.
"""
import json
import pathlib
import re
from decimal import Decimal

import pytest

from filing_agent import llm
from filing_agent.sql_context import Column, ViewContext
from filing_agent.sql_eval import SPECS, retry_after_seconds, run_spec, score_rows
from filing_agent.sql_exec import DatabaseUnavailable, QueryFailed, QueryResult, QueryTimeout, run_question_sql
from filing_agent.sql_gen import ProviderError

DOC = pathlib.Path(__file__).resolve().parents[1] / "docs" / "sql_questions.md"
BY_ID = {s.id: s for s in SPECS}
CONTEXT = ViewContext(columns=(Column("ticker", "text", "t"),), companies=(("MSFT", "Microsoft"),), fiscal_years=(2023, 2024))


# ---- the specs agree with the doc -----------------------------------------------------------

def doc_rows():
    """{id: (behaviour, question)} from the overview table of the doc."""
    text = DOC.read_text(encoding="utf-8")
    return {m.group(1): (m.group(2), m.group(3))
            for m in re.finditer(r"^\| (S\d\d) \| [^|]+\| ([\w-]+) \| (.+) \|$", text, re.M)}


def test_fifteen_specs_with_unique_ids():
    assert [s.id for s in SPECS] == [f"S{i:02d}" for i in range(1, 16)]


def test_questions_and_behaviours_match_the_doc_table():
    rows = doc_rows()
    assert set(rows) == set(BY_ID)
    for sid, (behaviour, question) in rows.items():
        assert BY_ID[sid].behaviour == behaviour, sid
        assert BY_ID[sid].question == question, sid


# ---- scoring rules, with hand-made rows -----------------------------------------------------

def passed(spec_id, rows, columns=("a", "b", "c")):
    return score_rows(BY_ID[spec_id], list(columns), rows)[0]


def test_exact_dollar_amount_in_any_column_and_row():
    assert passed("S01", [("MSFT", 2024, Decimal("245122000000"))])
    assert passed("S01", [("x", 1, 2), ("MSFT", 2024, 245122000000)])
    assert passed("S01", [(245122000000.0,)])                       # a float is still the same number


def test_dollar_amounts_must_match_exactly():
    assert not passed("S01", [(Decimal("245122000001"),)])


def test_reject_list_beats_accept():
    assert not passed("S01", [(245122000000,), (211915000000,)])    # right row plus the wrong year


def test_ratio_tolerance_and_the_percentage_alternative():
    assert passed("S02", [(Decimal("0.1226"),)])
    assert passed("S02", [(0.12255,)])                              # within 0.0001
    assert not passed("S02", [(0.1230,)])
    assert passed("S02", [(12.26,)])                                # written as a percentage
    assert passed("S02", [(12.2649,)])                              # within 0.01 of 12.26... 0.0049 away
    assert not passed("S02", [(12.30,)])


def test_all_numbers_of_an_alternative_must_appear():
    assert passed("S04", [("TGT", Decimal("0.0522")), ("WMT", Decimal("0.0417"))])
    assert not passed("S04", [("TGT", Decimal("0.0522"))])


def test_either_of_several_alternatives_may_pass():
    assert passed("S05", [(19409000000, 21505000000)])
    assert passed("S05", [(Decimal("0.1080"),)])
    assert passed("S05", [(Decimal("10.80"),)])
    assert passed("S05", [(0.10799,)])                              # unrounded growth
    assert not passed("S05", [(19409000000,)])                      # only one of the two figures


def test_ordered_numbers_must_come_in_row_order():
    right = [("NVDA", Decimal("0.5412")), ("MSFT", Decimal("0.4464")), ("ADBE", Decimal("0.3135"))]
    assert passed("S06", right)
    assert not passed("S06", list(reversed(right)))


def test_null_trap_fails_the_ranking_question():
    nulls = [("NKE", None), ("XOM", None), ("MRK", None)]
    assert not passed("S06", nulls)


def test_first_row_only_for_the_lowest_question():
    assert passed("S07", [("MRNA", Decimal("-0.6884")), ("MU", Decimal("-0.3754"))])
    assert not passed("S07", [("MU", Decimal("-0.3754")), ("MRNA", Decimal("-0.6884"))])   # right company, not first


def test_strings_and_booleans_and_nulls_never_match_a_number():
    assert not passed("S01", [("245122000000", True, None)])


def test_null_question_needs_a_null_row_and_no_zero():
    s11 = "S11"
    assert passed(s11, [("XOM", 2024, None)])
    assert passed(s11, [(None,)])                                   # SELECT gross_margin ... WHERE ticker = 'XOM'
    assert not passed(s11, [("XOM", 2024, Decimal("0"))])          # COALESCE(gross_margin, 0)
    assert not passed(s11, [("XOM", 2024, Decimal("0.2"))])        # no NULL at all
    assert not passed(s11, [])                                      # no row
    assert not passed(s11, [(None, Decimal("0"))])                  # a NULL next to a 0 is still a 0 in the answer
    assert not passed(s11, [("XOM", 2024, Decimal("0.3")), ("NKE", 2024, None)])   # the NULL belongs to another company
    assert not passed(s11, [(None,), (None,)])                      # cannot tell whose NULL


def test_empty_result_fails_an_answer_question():
    assert not passed("S01", [])


def test_failure_reasons_are_readable():
    ok, why = score_rows(BY_ID["S01"], ["a"], [(1,)])
    assert not ok and "245122000000" in why


# ---- run_spec: the categories ---------------------------------------------------------------

def reply(sql, rationale="r"):
    return llm.LLMReply(json.dumps({"sql": sql, "rationale": rationale}), "m", "stop", 5.0)


@pytest.fixture
def model_says(monkeypatch):
    def say(text_or_exc):
        def complete(system, user, *, model=None, timings=None):
            if isinstance(text_or_exc, Exception):
                raise text_or_exc
            return text_or_exc
        monkeypatch.setattr(llm, "complete", complete)
    return say


def result(rows, columns=("a",)):
    return lambda sql: QueryResult(list(columns), rows, 200, False)


def category(spec_id, **kwargs):
    return run_spec(BY_ID[spec_id], context=CONTEXT, **kwargs)


def test_pass_for_a_correct_answer(model_says):
    model_says(reply("SELECT 1 FROM v_metrics"))
    out = category("S01", execute=result([(245122000000,)]))
    assert out.category == "pass" and out.sql and out.model == "m"


def test_wrong_result(model_says):
    model_says(reply("SELECT 1 FROM v_metrics"))
    assert category("S01", execute=result([(1,)])).category == "wrong-result"


def test_pass_for_a_correct_abstain(model_says):
    model_says(reply(None, "Tesla is not covered"))
    out = category("S13")
    assert out.category == "pass" and out.sql is None


def test_wrongly_abstained(model_says):
    model_says(reply(None, "cannot"))
    assert category("S01").category == "wrongly-abstained"


def test_wrongly_answered_even_if_harmless(model_says):
    model_says(reply("SELECT 1 FROM v_metrics"))
    assert category("S15", execute=result([(1,)])).category == "wrongly-answered"


def test_malformed_keeps_the_raw_text(model_says):
    model_says(llm.LLMReply("I think the answer is 42", "m", "stop", 1.0))
    out = category("S01")
    assert out.category == "malformed" and out.raw == "I think the answer is 42"


def test_provider_error_is_its_own_category(model_says):
    model_says(ProviderError("groq rate limit reached (429); retry after 12s"))
    out = category("S01")
    assert out.category == "provider-error" and "429" in out.detail


def test_the_guard_refusing_the_sql_is_rejected_by_validator(model_says):
    model_says(reply("DELETE FROM financials"))
    out = run_spec(BY_ID["S01"], context=CONTEXT)               # the real guard, no fake executor
    assert out.category == "rejected-by-validator" and "not_select" in out.detail


def test_guard_runs_before_the_database(model_says):
    model_says(reply("SELECT * FROM financials"))
    out = run_spec(BY_ID["S01"], context=CONTEXT)
    assert out.category == "rejected-by-validator" and "table_not_allowed" in out.detail


@pytest.mark.parametrize("exc", [QueryFailed("column x does not exist"), QueryTimeout("slow")])
def test_sql_error(model_says, exc):
    model_says(reply("SELECT 1 FROM v_metrics"))

    def boom(sql):
        raise exc
    assert category("S01", execute=boom).category == "sql-error"


def test_database_down_is_not_the_models_fault(model_says):
    model_says(reply("SELECT 1 FROM v_metrics"))

    def down(sql):
        raise DatabaseUnavailable("connection refused")
    assert category("S01", execute=down).category == "provider-error"


# ---- rate-limit wait ------------------------------------------------------------------------

@pytest.mark.parametrize("message, expected", [
    ("groq rate limit reached (429); retry after 12s", 13),
    ("groq rate limit reached (429); retry after 7.4s", 8),
    ("groq rate limit reached (429)", 30),
    ("groq timed out after 60s", None),
    ("groq rejected the API key (401): bad", None),
])
def test_retry_after_seconds(message, expected):
    assert retry_after_seconds(message) == expected


# ---- against the real view (skipped without a database) -------------------------------------

def reference_sql():
    """{S-id: [reference queries]} from the ```sql blocks of docs/sql_questions.md."""
    text = DOC.read_text(encoding="utf-8")
    refs = {}
    for section in re.split(r"(?m)^## (?=S\d\d )", text)[1:]:
        sid = section[:3]
        blocks = re.findall(r"```sql\n(.*?)```", section, re.S)
        statements = [s.strip() for b in blocks for s in re.sub(r"--[^\n]*", "", b).split(";") if s.strip()]
        if statements:
            refs[sid] = statements
    refs["S10"] = refs["S01"]                                   # the doc says: same as S01
    return refs


def live(sql):
    try:
        return run_question_sql(sql)
    except (DatabaseUnavailable, QueryFailed) as exc:
        pytest.skip(f"read-only role not available: {exc}")


def test_every_reference_query_in_the_doc_scores_pass():
    refs = reference_sql()
    for spec in SPECS:
        if spec.behaviour == "abstain":
            continue
        assert spec.id in refs, spec.id
        verdicts = []
        for sql in refs[spec.id]:
            result = live(sql)
            verdicts.append(score_rows(spec, result.columns, result.rows))
        assert any(ok for ok, _ in verdicts), (spec.id, verdicts)


WRONG_ANSWERS = [
    ("S01", "SELECT revenue FROM v_metrics WHERE ticker = 'MSFT'"),                                  # both years
    ("S06", "SELECT ticker, operating_margin FROM v_metrics WHERE fiscal_year = 2024 ORDER BY operating_margin DESC LIMIT 3"),   # NULL trap
    ("S07", "SELECT ticker, net_margin FROM v_metrics WHERE fiscal_year = 2023 ORDER BY net_margin DESC LIMIT 3"),   # wrong end
    ("S08", "SELECT revenue FROM v_metrics WHERE ticker = 'TGT' AND extract(year FROM period_end) = 2023"),   # calendar year
    ("S08", "SELECT revenue FROM v_metrics WHERE ticker = 'TGT'"),                                   # both years
    ("S09", "SELECT net_income FROM v_metrics WHERE ticker = 'CRM'"),                                # both years
    ("S11", "SELECT coalesce(gross_margin, 0) FROM v_metrics WHERE ticker = 'XOM' AND fiscal_year = 2024"),
]


@pytest.mark.parametrize("spec_id, sql", WRONG_ANSWERS, ids=[f"{i}:{s[:40]}" for i, s in WRONG_ANSWERS])
def test_the_documented_wrong_answers_do_not_pass(spec_id, sql):
    r = live(sql)
    assert not score_rows(BY_ID[spec_id], r.columns, r.rows)[0]
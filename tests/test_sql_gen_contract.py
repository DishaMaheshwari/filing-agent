"""The sql_gen contract: what counts as a valid SqlPlan, and which errors exist."""
import dataclasses

import pytest

from filing_agent import sql_gen
from filing_agent.sql_gen import MalformedOutput, ProviderError, SqlGenError, SqlPlan


def test_answer_plan():
    plan = SqlPlan(sql="SELECT revenue FROM v_metrics", rationale="one metric, one company")
    assert plan.sql == "SELECT revenue FROM v_metrics"
    assert plan.abstained is False


def test_abstain_plan_needs_a_reason():
    plan = SqlPlan(sql=None, rationale="fiscal 2025 is outside the data (2023-2024)")
    assert plan.abstained is True


@pytest.mark.parametrize("rationale", ["", "   ", "\n"])
def test_abstain_without_a_reason_is_malformed(rationale):
    with pytest.raises(MalformedOutput, match="rationale"):
        SqlPlan(sql=None, rationale=rationale)


@pytest.mark.parametrize("sql", ["", "   ", "\n"])
def test_empty_sql_string_is_malformed_not_an_abstain(sql):
    # A model that writes "" instead of null has broken the contract; we do not repair it.
    with pytest.raises(MalformedOutput, match="empty string"):
        SqlPlan(sql=sql, rationale="some reason")


@pytest.mark.parametrize("sql", [5, ["SELECT 1"], {"q": 1}, True])
def test_non_string_sql_is_malformed(sql):
    with pytest.raises(MalformedOutput, match="sql must be"):
        SqlPlan(sql=sql, rationale="some reason")


def test_non_string_rationale_is_malformed():
    with pytest.raises(MalformedOutput, match="rationale must be"):
        SqlPlan(sql="SELECT 1", rationale=None)


def test_answer_may_have_a_blank_rationale():
    # Small models often skip the explanation on a good query; that is not worth failing on.
    assert SqlPlan(sql="SELECT 1", rationale="").abstained is False


def test_malformed_output_carries_the_raw_text():
    with pytest.raises(MalformedOutput) as caught:
        SqlPlan(sql="", rationale="x", raw='{"sql": "", "rationale": "x"}')
    assert caught.value.raw == '{"sql": "", "rationale": "x"}'


def test_plan_is_immutable():
    plan = SqlPlan(sql="SELECT 1", rationale="r")
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.sql = "DROP TABLE financials"


def test_both_failures_share_a_base_class_but_are_distinct():
    assert issubclass(MalformedOutput, SqlGenError)
    assert issubclass(ProviderError, SqlGenError)
    assert not issubclass(MalformedOutput, ProviderError)
    assert not issubclass(ProviderError, MalformedOutput)


@pytest.mark.parametrize("question", ["", "   ", None, 42])
def test_blank_question_is_a_caller_bug(question):
    with pytest.raises(ValueError):
        sql_gen.generate_sql(question)

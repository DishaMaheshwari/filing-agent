"""parse_reply and generate_sql: what the model's text becomes, and the wiring around the call.

No network and no database: the provider is replaced by a fake, the context is built by hand.
"""
import json

import pytest

from filing_agent import llm
from filing_agent.sql_context import Column, ViewContext
from filing_agent.sql_gen import MalformedOutput, ProviderError, SqlPlan, generate_sql, parse_reply

SQL = "SELECT ticker, revenue FROM v_metrics WHERE ticker = 'MSFT'"
CONTEXT = ViewContext(
    columns=(Column("ticker", "text", "Stock ticker symbol."), Column("revenue", "numeric", "Revenue in USD.")),
    companies=(("MSFT", "Microsoft"),),
    fiscal_years=(2023, 2024),
)


def reply(sql=SQL, rationale="because"):
    return json.dumps({"sql": sql, "rationale": rationale})


# ---- parse_reply: accepted shapes -----------------------------------------------------------

def test_plain_json_answer():
    plan = parse_reply(reply(), model="m", latency_ms=12.5)
    assert isinstance(plan, SqlPlan)
    assert (plan.sql, plan.rationale, plan.model, plan.latency_ms) == (SQL, "because", "m", 12.5)
    assert not plan.abstained and plan.raw == reply()


def test_abstain():
    plan = parse_reply(reply(None, "Tesla is not covered"))
    assert plan.abstained and plan.sql is None and plan.rationale == "Tesla is not covered"


def test_surrounding_whitespace_and_pretty_printing_are_fine():
    pretty = "\n\n" + json.dumps({"sql": SQL, "rationale": "r"}, indent=2) + "\n  "
    assert parse_reply(pretty).sql == SQL


@pytest.mark.parametrize("fence", ["```json\n{}\n```", "```\n{}\n```", "```JSON\n{}\n```", "  ```json\n{}\n```  \n"])
def test_a_code_fence_is_the_one_tolerance(fence):
    assert parse_reply(fence.replace("{}", reply())).sql == SQL


def test_extra_keys_are_ignored():
    text = json.dumps({"sql": SQL, "rationale": "r", "confidence": 0.9})
    assert parse_reply(text).sql == SQL


def test_sql_with_newlines_and_quotes_survives():
    sql = "SELECT ticker\nFROM v_metrics\nWHERE ticker = 'MSFT' -- \"x\""
    assert parse_reply(reply(sql)).sql == sql


# ---- parse_reply: everything else is malformed, and keeps the raw text ----------------------

MALFORMED = [
    ("", "empty"),
    ("   \n", "empty"),
    ("not json at all", "not valid JSON"),
    ("Sure! " + json.dumps({"sql": SQL, "rationale": "r"}), "not valid JSON"),        # prose before
    (json.dumps({"sql": SQL, "rationale": "r"}) + " Hope that helps.", "not valid JSON"),  # prose after
    ("```json\n" + json.dumps({"sql": SQL, "rationale": "r"}) + "\n``` Done.", "not valid JSON"),
    ('{"sql": "SELECT 1", "rationale": "cut off', "not valid JSON"),
    ("[1, 2]", "JSON object"),
    ('"just a string"', "JSON object"),
    ("null", "JSON object"),
    (json.dumps({"rationale": "r"}), "missing key(s): sql"),
    (json.dumps({"sql": SQL}), "missing key(s): rationale"),
    (json.dumps({}), "missing key(s): sql, rationale"),
    (json.dumps({"sql": "", "rationale": "r"}), "empty string"),                        # "" is not null
    (json.dumps({"sql": "   ", "rationale": "r"}), "empty string"),
    (json.dumps({"sql": 5, "rationale": "r"}), "string or null"),
    (json.dumps({"sql": ["SELECT 1"], "rationale": "r"}), "string or null"),
    (json.dumps({"sql": SQL, "rationale": None}), "rationale must be a string"),
    (json.dumps({"sql": None, "rationale": ""}), "must give a rationale"),              # abstain needs a reason
    (json.dumps({"sql": None, "rationale": "  "}), "must give a rationale"),
]


@pytest.mark.parametrize("text, fragment", MALFORMED, ids=[f"{i}:{t[:30]!r}" for i, (t, _) in enumerate(MALFORMED)])
def test_malformed(text, fragment):
    with pytest.raises(MalformedOutput) as caught:
        parse_reply(text)
    assert fragment in str(caught.value)
    assert caught.value.raw == text


def test_a_reply_cut_off_by_the_token_limit_says_so():
    with pytest.raises(MalformedOutput, match="cut off") as caught:
        parse_reply('{"sql": "SELECT 1', finish_reason="length")
    assert caught.value.raw == '{"sql": "SELECT 1'


def test_an_empty_reply_cut_off_by_the_limit_says_so():
    # what a reasoning model returns when its thinking used up max_tokens
    with pytest.raises(MalformedOutput, match="token limit"):
        parse_reply("", finish_reason="length")


# ---- generate_sql: the wiring ---------------------------------------------------------------

@pytest.fixture
def fake_llm(monkeypatch):
    calls = []

    def complete(system, user, *, model=None, timings=None):
        calls.append({"system": system, "user": user, "model": model})
        return llm.LLMReply(text=reply(), model=model or "fake-model", finish_reason="stop", latency_ms=7.0)

    monkeypatch.setattr(llm, "complete", complete)
    return calls


def test_generate_sql_builds_prompts_calls_the_model_and_parses(fake_llm):
    plan = generate_sql("  What was Microsoft's revenue in fiscal 2024?  ", model="some/model", context=CONTEXT)
    assert plan.sql == SQL and plan.model == "some/model" and plan.latency_ms == 7.0
    (call,) = fake_llm
    assert call["model"] == "some/model"
    assert call["user"] == "Question: What was Microsoft's revenue in fiscal 2024?"
    assert "v_metrics" in call["system"] and "MSFT (Microsoft)" in call["system"] and "2023, 2024" in call["system"]


def test_the_question_never_enters_the_system_prompt(fake_llm):
    generate_sql("ZZZ-UNIQUE-QUESTION-TEXT", context=CONTEXT)
    assert "ZZZ-UNIQUE-QUESTION-TEXT" not in fake_llm[0]["system"]
    assert "ZZZ-UNIQUE-QUESTION-TEXT" in fake_llm[0]["user"]


def test_model_defaults_to_none_so_llm_picks_it_from_the_environment(fake_llm):
    generate_sql("q?", context=CONTEXT)
    assert fake_llm[0]["model"] is None


def test_blank_question_is_a_caller_bug(fake_llm):
    for bad in ("", "  ", None, 3):
        with pytest.raises(ValueError):
            generate_sql(bad, context=CONTEXT)
    assert fake_llm == []                      # the model was never called


def test_malformed_model_output_propagates_with_raw(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda s, u, *, model=None, timings=None: llm.LLMReply("oops", "m", "stop", 1.0))
    with pytest.raises(MalformedOutput) as caught:
        generate_sql("q?", context=CONTEXT)
    assert caught.value.raw == "oops"


def test_cut_off_reply_is_reported_as_such(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda s, u, *, model=None, timings=None: llm.LLMReply("", "m", "length", 1.0))
    with pytest.raises(MalformedOutput, match="token limit"):
        generate_sql("q?", context=CONTEXT)


def test_provider_errors_propagate_unchanged(monkeypatch):
    def boom(*a, **k):
        raise ProviderError("groq rate limit reached (429)")
    monkeypatch.setattr(llm, "complete", boom)
    with pytest.raises(ProviderError, match="429"):
        generate_sql("q?", context=CONTEXT)


def test_context_is_read_when_not_given_and_timed(monkeypatch, fake_llm):
    from filing_agent import sql_context
    monkeypatch.setattr(sql_context, "get_context", lambda: CONTEXT)
    timings = {}
    generate_sql("q?", timings=timings)
    assert "sql_context" in timings


def test_end_to_end_with_the_fake_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    plan = generate_sql("Why did Intel's margin fall?", context=CONTEXT)
    assert plan.abstained and plan.rationale == "fake provider"
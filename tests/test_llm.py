"""The provider seam: configuration, the fake provider, and how each failure is classified.

No test here touches the network; requests.post is replaced.
"""
import pytest
import requests

from filing_agent import llm
from filing_agent.sql_gen import ProviderError

KEY = "gsk_" + "k" * 52


class FakeResponse:
    def __init__(self, status=200, body=None, headers=None, text=""):
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.text = text

    def json(self):
        if self._body is None:
            raise ValueError("not json")
        return self._body


def ok_body(content='{"sql": null, "rationale": "r"}', finish="stop"):
    return {
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 40},
    }


@pytest.fixture
def groq(monkeypatch):
    """Provider groq with a key and model set, and requests.post captured."""
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL", "qwen/qwen3.8-27b")
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    calls = []
    state = {"response": FakeResponse(200, ok_body()), "raises": None}

    def post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        if state["raises"]:
            raise state["raises"]
        return state["response"]

    monkeypatch.setattr(llm.requests, "post", post)
    return type("G", (), {"calls": calls, "state": state})


# ---- fake provider and configuration ------------------------------------------------------

def test_fake_provider_returns_the_canned_text(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setattr(llm, "FAKE_REPLY", '{"sql": "SELECT 1", "rationale": "x"}')
    reply = llm.complete("sys", "usr")
    assert reply.text == '{"sql": "SELECT 1", "rationale": "x"}'
    assert reply.finish_reason == "stop"


def test_unknown_provider_is_a_provider_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(ProviderError, match="unknown LLM_PROVIDER"):
        llm.complete("s", "u")


def test_missing_key_is_a_provider_error(groq, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "  ")
    with pytest.raises(ProviderError, match="GROQ_API_KEY"):
        llm.complete("s", "u")
    assert groq.calls == []          # never reached the network


def test_missing_model_is_a_provider_error(groq, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "")
    with pytest.raises(ProviderError, match="LLM_MODEL"):
        llm.complete("s", "u")


def test_model_argument_overrides_the_environment(groq):
    llm.complete("s", "u", model="openai/gpt-oss-20b")
    assert groq.calls[0]["json"]["model"] == "openai/gpt-oss-20b"


# ---- the request that is sent -------------------------------------------------------------

def test_request_shape(groq):
    llm.complete("SYSTEM TEXT", "USER TEXT")
    call = groq.calls[0]
    assert call["url"] == llm.GROQ_URL
    assert call["headers"] == {"Authorization": f"Bearer {KEY}"}
    assert call["json"]["temperature"] == 0
    assert call["json"]["max_tokens"] == llm.MAX_TOKENS
    assert call["json"]["messages"] == [
        {"role": "system", "content": "SYSTEM TEXT"},
        {"role": "user", "content": "USER TEXT"},
    ]
    assert call["timeout"] == llm.TIMEOUT_S


def test_reasoning_effort_goes_to_gpt_oss_only(groq, monkeypatch):
    llm.complete("s", "u")                                        # qwen
    assert "reasoning_effort" not in groq.calls[0]["json"]
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-120b")
    llm.complete("s", "u")
    assert groq.calls[1]["json"]["reasoning_effort"] == "low"     # default
    monkeypatch.setenv("LLM_REASONING_EFFORT", "high")
    llm.complete("s", "u")
    assert groq.calls[2]["json"]["reasoning_effort"] == "high"


# ---- the reply ----------------------------------------------------------------------------

def test_reply_fields(groq):
    reply = llm.complete("s", "u")
    assert reply.text == '{"sql": null, "rationale": "r"}'
    assert reply.model == "qwen/qwen3.8-27b"
    assert reply.finish_reason == "stop"
    assert reply.prompt_tokens == 120 and reply.completion_tokens == 40
    assert reply.latency_ms >= 0


def test_cut_off_reply_is_returned_not_raised(groq):
    # gpt-oss with a tiny max_tokens: empty text, finish_reason "length". Judging that is the parser's job.
    groq.state["response"] = FakeResponse(200, ok_body(content="", finish="length"))
    reply = llm.complete("s", "u")
    assert reply.text == "" and reply.finish_reason == "length"


def test_null_content_becomes_empty_text(groq):
    groq.state["response"] = FakeResponse(200, ok_body(content=None))
    assert llm.complete("s", "u").text == ""


@pytest.mark.parametrize("body", [{}, {"choices": []}, {"choices": [{}]}, {"choices": ["x"]}, None])
def test_unexpected_response_shape_is_a_provider_error(groq, body):
    groq.state["response"] = FakeResponse(200, body)
    with pytest.raises(ProviderError, match="unexpected shape"):
        llm.complete("s", "u")


def test_timings_are_recorded(groq):
    timings = {}
    llm.complete("s", "u", timings=timings)
    assert "llm" in timings and timings["llm"] >= 0


# ---- failures are provider errors, and never leak the key ----------------------------------

def err_body(message):
    return {"error": {"message": message, "type": "x", "code": "y"}}


def test_bad_key(groq):
    groq.state["response"] = FakeResponse(401, err_body("Invalid API Key"))
    with pytest.raises(ProviderError, match="rejected the API key"):
        llm.complete("s", "u")


def test_unknown_model(groq):
    groq.state["response"] = FakeResponse(404, err_body("The model `x` does not exist"))
    with pytest.raises(ProviderError, match="does not know the model"):
        llm.complete("s", "u")


def test_rate_limit_mentions_retry_after(groq):
    groq.state["response"] = FakeResponse(429, err_body("limit"), headers={"retry-after": "37"})
    with pytest.raises(ProviderError, match=r"rate limit.*retry after 37s"):
        llm.complete("s", "u")


def test_server_error_with_non_json_body(groq):
    groq.state["response"] = FakeResponse(503, None, text="upstream unavailable")
    with pytest.raises(ProviderError, match="groq error 503: upstream unavailable"):
        llm.complete("s", "u")


def test_key_is_scrubbed_from_error_text(groq):
    groq.state["response"] = FakeResponse(400, err_body(f"bad request for {KEY}"))
    with pytest.raises(ProviderError) as caught:
        llm.complete("s", "u")
    assert KEY not in str(caught.value) and "<key>" in str(caught.value)


def test_timeout(groq):
    groq.state["raises"] = requests.Timeout("slow")
    with pytest.raises(ProviderError, match="timed out"):
        llm.complete("s", "u")


def test_connection_failure(groq):
    groq.state["raises"] = requests.ConnectionError("no route")
    with pytest.raises(ProviderError, match="could not reach groq"):
        llm.complete("s", "u")
"""The one place that talks to the language model provider.

`complete(system, user)` sends one chat request and returns an `LLMReply`. Nothing else 
in the project imports a provider SDK or knows a provider's URL, so swapping provider means
changing this file and two env variables.

Configuration (environment, normally from .env):
    LLM_PROVIDER     groq | fake
    LLM_MODEL        the provider's model id, eg openai/gpt-oss-20b
    GROQ_API_KEY     the key for the groq provider
    LLM_REASONING_EFFORT  low | medium | high

Anything wrong with the environment (unknown provider, missing key or model,
bad key, unknown model name, rate limit, timeout, network) raises `swl_gen.ProvideError`. 
Those are never the model's fault. What the model said, including en empty or cut-off reply is returned as is;
judging it is the parser's job.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import requests
from dotenv import load_dotenv

from filing_agent.sql_gen import ProviderError
from filing_agent.timing import stage

load_dotenv()

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
TIMEOUT_S = 60

# gpt-oss models think before answering and the thinking counts against max_tokens. With a small
# limit they return an empty answer and finish_reason "length" (seen with max_tokens=20).
MAX_TOKENS = 2048
TEMPERATURE = 0

# What the "fake" provider returns. Tests replace it with monkeypatch.setattr.
FAKE_REPLY = '{"sql": null, "rationale": "fake provider"}'

@dataclass(frozen=True)
class LLMReply:
    text: str
    model: str
    finish_reason: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None= None    # for reasoning models this includes the thinking

def complete(system: str, user: str, *, model:str | None = None, timings: dict | None=None) -> LLMReply:
    """Send one system + user message to the configured provider and return its reply"""
    provider = os.environ.get("LLM_PROVIDER", "groq").strip().lower()
    send = _PROVIDERS.get(provider)
    if send is None: 
        raise ProviderError(f"unknown LLM_PROVIDER {provider!r}; choose one of {sorted(_PROVIDERS)}")
    model = (model or os.environ.get('LLM_MODEL', "")).strip()
    with stage(timings, "llm"):
        return send(system, user, model)

def _fake(system: str, user: str, model: str) -> LLMReply:
    return LLMReply(text=FAKE_REPLY, model=model or "fake", finish_reason="stop", latency_ms=0.0)

def _groq(system: str, user: str, model: str) -> LLMReply:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise ProviderError("GROQ_API_KEY is not set; add it to .env")
    if not model: 
        raise ProviderError("no model chosen, set LLM_MODEL in .env")
    
    body = {
        "model": model,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    if model.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = os.environ.get("LLM_REASONING_EFFORT", "low").strip() or "low"

    start = time.perf_counter()
    try:
        response = requests.post(GROQ_URL, headers = {"Authorization": f"Bearer {key}"}, json = body, timeout=TIMEOUT_S)
    except requests.Timeout as exc:
        raise ProviderError(f"groq timed out after {TIMEOUT_S}s") from exc
    except requests.RequestException as exc:
        raise ProviderError(f"could not reach groq: {type(exc).__name__}") from exc
    latency_ms = (time.perf_counter() - start) * 1000

    if response.status_code != 200:
        raise ProviderError(_describe_error(response, key, model))
    
    try:
        data = response.json()
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        finish_reason = choice.get("finish_reason") or ""
        usage = data.get("usage") or {}
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ProviderError("groq returned a response in an unexpected shape") from exc
    
    return LLMReply(
        text = text,
        model = model,
        finish_reason=finish_reason,
        latency_ms=latency_ms,
        prompt_tokens = usage.get("prompt_tokens"),
        completion_tokens = usage.get("completion_tokens"),
    )

def _describe_error(response: requests.Response, key: str, model: str) -> str:
    """One readable line for a non-200 reply. Never includes the key."""
    status = response.status_code
    try:
        detail = response.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        detail = response.text[:200]
    detail = str(detail).replace(key, "<key>")
    if status == 401:
        return f"groq rejected the API key (401): {detail}"
    if status == 404:
        return f"groq does not know the model {model!r} (404): {detail}"
    if status == 429:
        wait = response.headers.get("retry-after")
        return f"groq rate limit reached (429); retry after {wait}s" if wait else "groq rate limit reached (429)"
    return f"groq error {status}: {detail}"


_PROVIDERS = {"groq": _groq, "fake": _fake}




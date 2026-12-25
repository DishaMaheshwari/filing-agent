"""Question -> SQL over v_metrics: the contract.

`generate_sql(question)` asks a language model to turn one natural-language question into
one SQL query over the `v_metrics` view, and returns it as a `SqlPlan`.

What a caller can get back
--------------------------
1. An answer:   `plan.sql` is a string, `plan.rationale` says why this query.
2. An abstain:  `plan.sql` is None and `plan.rationale` says why no query can answer the
                question (company or year not in the data, a "why" question that needs the
                filing text, a request that is not about the metrics). An abstain is a
                correct result, not an error. It must always carry a reason.
3. `MalformedOutput`:  the model replied, but not in the agreed shape: not JSON, a missing
                key, a wrong type, empty or truncated text, a refusal. The raw text is on
                `.raw`. With open-weights models this is a common outcome, so it is tracked
                per model.
4. `ProviderError`:  no usable reply because of the environment: network down, bad key,
                timeout, unknown model name. Not the model's fault. Callers and evaluations
                must never count it against a model.

What this module does NOT do
----------------------------
- It does not check that the SQL is a single SELECT from v_metrics. That is the validator's
  job. The prompt asks for it, the validator guarantees it.
- It does not run the SQL, retry, or write the final answer for the user.
- It never writes to the database. It reads it only to build the prompt's context (the view's
  column descriptions, and the real ticker and fiscal-year lists).

Strictness
----------
The shape is checked, nothing is repaired. In particular `sql: ""` is NOT turned into an
abstain: a model that writes an empty string instead of null has broken the contract, and we
want that visible in the per-model numbers.

There is exactly one tolerance: the JSON object may be wrapped in a Markdown code fence
(```json ... ```). That is formatting, not content. Prose around the JSON, extra thinking text
or a reply cut off by the token limit are all MalformedOutput. Extra keys in the object are ignored.

Pipeline of generate_sql: context (sql_context) -> prompts (sql_prompt) -> llm.complete -> parse_reply.

"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from filing_agent.timing import stage


class SqlGenError(Exception):
    """Base class for everything this module raises on purpose."""


class MalformedOutput(SqlGenError):
    """The model answered, but not in the agreed shape. `.raw` holds what it said."""

    def __init__(self, message: str, raw: str = "") -> None:
        super().__init__(message)
        self.raw = raw


class ProviderError(SqlGenError):
    """No usable reply because of the environment (network, auth, timeout, model name)."""


@dataclass(frozen=True)
class SqlPlan:
    """The parsed result of one generation call.

    sql         the query, or None when the model abstained.
    rationale   the model's one-line reason. Required (non-blank) when abstaining.
    raw         the model's text exactly as returned, kept for debugging and model comparison.
    model       the model that produced it, so results from different models can be told apart.
    latency_ms  wall-clock time of the call.
    """

    sql: str | None
    rationale: str
    raw: str = ""
    model: str = ""
    latency_ms: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.rationale, str):
            raise MalformedOutput(f"rationale must be a string, got {type(self.rationale).__name__}", self.raw)
        if self.sql is not None:
            if not isinstance(self.sql, str):
                raise MalformedOutput(f"sql must be a string or null, got {type(self.sql).__name__}", self.raw)
            if not self.sql.strip():
                raise MalformedOutput("sql is an empty string; an abstain must be null", self.raw)
        elif not self.rationale.strip():
            raise MalformedOutput("an abstain (sql null) must give a rationale", self.raw)

    @property
    def abstained(self) -> bool:
        return self.sql is None

_FENCE = re.compile(r"^```[A-Za-z]*[ \t]*\n?(.*?)\n?```$", re.DOTALL)

def parse_reply(text: str, *, finish_reason: str = "", model: str = "", latency_ms: float = 0.0) -> SqlPlan:
    """Turn the model's text into a SqlPlan, or raise MalformedOutput (with `.raw` set to `text`)."""
    if not text or not text.strip():
        hint = " (cut off by the token limit before any answer)" if finish_reason == "length" else ""
        raise MalformedOutput("the reply is empty" + hint, text or "")
    body = text.strip()
    fenced = _FENCE.match(body)
    if fenced:
        body = fenced.group(1).strip()
    try:
        obj = json.loads(body)
    except ValueError as exc:
        why = "the reply was cut off by the token limit" if finish_reason == "length" else "the reply is not valid JSON"
        raise MalformedOutput(f"{why}: {exc}", text) from exc
    if not isinstance(obj, dict):
        raise MalformedOutput(f"the reply must be a JSON object, got {type(obj).__name__}", text)
    missing = [key for key in ("sql", "rationale") if key not in obj]
    if missing:
        raise MalformedOutput(f"the reply is missing key(s): {', '.join(missing)}", text)
    return SqlPlan(sql=obj["sql"], rationale=obj["rationale"], raw=text, model=model, latency_ms=latency_ms)


def generate_sql(
    question: str, *, model: str | None = None, context=None, timings: dict | None = None
) -> SqlPlan:
    """Turn `question` into a SqlPlan. See the module docstring for every possible outcome.

    Raises ValueError for a blank question (a bug in the caller, not a model outcome),
    MalformedOutput or ProviderError as described above.
    `model` overrides LLM_MODEL for this call (used to compare models).
    `context` is a sql_context.ViewContext; by default it is read from the database once per process.
    `timings` follows the convention of timing.stage: pass a dict to collect per-stage ms
    ("sql_context", "llm").
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    # Imported here, not at the top: llm and sql_context import ProviderError from this module.
    from filing_agent import llm
    from filing_agent.sql_context import get_context
    from filing_agent.sql_prompt import build_system_prompt, build_user_prompt

    if context is None:
        with stage(timings, "sql_context"):
            context = get_context()
    reply = llm.complete(build_system_prompt(context), build_user_prompt(question), model=model, timings=timings)
    return parse_reply(reply.text, finish_reason=reply.finish_reason, model=reply.model, latency_ms=reply.latency_ms)
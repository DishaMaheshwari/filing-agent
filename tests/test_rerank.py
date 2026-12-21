"""Reranking logic with a fake model: no download, no inference."""
import logging

import pytest

from filing_agent import rerank


class FakeModel:
    """Scores a pair by looking the chunk text up in `scores`; records what it was asked."""

    def __init__(self, scores):
        self.scores = scores
        self.pairs = None

    def tokenizer(self, question, text, truncation=False):
        return {"input_ids": list(range(len(question.split()) + len(text.split())))}

    def predict(self, pairs, batch_size=16):
        self.pairs = pairs
        return [self.scores[text] for _, text in pairs]


def row(chunk_id, embed_text=None, text=None):
    return {"chunk_id": chunk_id, "embed_text": embed_text or f"embed {chunk_id}", "text": text or f"cite {chunk_id}"}


def test_orders_by_score_keeps_top_n_and_records_both_positions():
    rows = [row("A"), row("B"), row("C"), row("D")]
    model = FakeModel({"embed A": 0.1, "embed B": 0.9, "embed C": 0.5, "embed D": 0.7})
    out = rerank.rerank("q", rows, top_n=3, model=model)
    assert [r["chunk_id"] for r in out] == ["B", "D", "C"]
    assert [r["rerank_rank"] for r in out] == [1, 2, 3]
    assert [r["fused_rank"] for r in out] == [2, 4, 3]
    assert out[0]["rerank_score"] == pytest.approx(0.9)


def test_keeps_original_fields_and_does_not_modify_the_input():
    rows = [dict(row("A"), ranks={"dense": 1, "keyword": None}), row("B")]
    model = FakeModel({"embed A": 0.2, "embed B": 0.8})
    out = rerank.rerank("q", rows, model=model)
    assert out[1]["ranks"] == {"dense": 1, "keyword": None}
    assert "rerank_score" not in rows[0] and "fused_rank" not in rows[0]


def test_equal_scores_keep_the_fused_order():
    rows = [row("A"), row("B"), row("C")]
    model = FakeModel({"embed A": 0.5, "embed B": 0.5, "embed C": 0.5})
    assert [r["chunk_id"] for r in rerank.rerank("q", rows, model=model)] == ["A", "B", "C"]


def test_top_n_larger_than_the_candidates_returns_them_all():
    rows = [row("A"), row("B")]
    model = FakeModel({"embed A": 0.1, "embed B": 0.2})
    assert len(rerank.rerank("q", rows, top_n=8, model=model)) == 2


def test_no_candidates_means_no_model_call():
    model = FakeModel({})
    assert rerank.rerank("q", [], model=model) == []
    assert model.pairs is None


def test_scores_embed_text_by_default_and_text_when_asked():
    rows = [row("A", embed_text="clean body", text="body + Table of Contents 42")]
    model = FakeModel({"clean body": 1.0, "body + Table of Contents 42": 2.0})
    rerank.rerank("q", rows, model=model)
    assert model.pairs == [("q", "clean body")]
    rerank.rerank("q", rows, model=model, text_field="text")
    assert model.pairs == [("q", "body + Table of Contents 42")]


def test_warns_when_a_pair_is_too_long_and_stays_quiet_otherwise(caplog):
    long_text = "word " * 600
    rows = [row("A", embed_text=long_text), row("B", embed_text="short")]
    model = FakeModel({long_text: 0.1, "short": 0.2})
    with caplog.at_level(logging.WARNING, logger="filing_agent.rerank"):
        rerank.rerank("q", rows, model=model)
    assert "1 of 2 pairs exceed 512 tokens" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="filing_agent.rerank"):
        rerank.rerank("q", [row("B", embed_text="short")], model=FakeModel({"short": 0.2}))
    assert caplog.text == ""


def test_records_tokenize_and_predict_time_when_given_a_timings_dict():
    timings = {}
    rerank.rerank("q", [row("A")], model=FakeModel({"embed A": 0.5}), timings=timings)
    assert set(timings) == {"rerank_tokenize", "rerank_predict"}


def test_unknown_model_name_is_rejected():
    with pytest.raises(ValueError):
        rerank.get_reranker("nope")


@pytest.mark.skipif(not (rerank.MODEL_ROOT / "reranker-minilm").exists(), reason="reranker not downloaded yet")
def test_real_model_puts_the_answer_first():
    rows = [
        {"chunk_id": "lease", "embed_text": "We lease office space under operating leases expiring through 2035."},
        {"chunk_id": "answer", "embed_text": "Microsoft Cloud revenue increased 23% to $137.4 billion."},
        {"chunk_id": "legal", "embed_text": "We are subject to various legal proceedings and claims."},
    ]
    out = rerank.rerank("How much did Microsoft Cloud revenue increase?", rows, top_n=3)
    assert out[0]["chunk_id"] == "answer" and out[0]["fused_rank"] == 2
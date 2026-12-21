"""search_reranked wiring, with hybrid search and the model faked: no database, no inference."""
from filing_agent import rerank, search


class FakeModel:
    def __init__(self, scores):
        self.scores = scores

    def tokenizer(self, question, text, truncation=False):
        return {"input_ids": [0] * 10}

    def predict(self, pairs, batch_size=16):
        return [self.scores[text] for _, text in pairs]


def candidates(n):
    return [{"chunk_id": f"C{i}", "embed_text": f"embed C{i}", "ranks": {"dense": i, "keyword": None}}
            for i in range(1, n + 1)]


def wire(monkeypatch, n_candidates=30, scores=None):
    calls = {}

    def fake_hybrid(question, k, ticker, fiscal_year, item, timings=None, **kwargs):
        calls["hybrid"] = (question, k, ticker, fiscal_year, item)
        return candidates(n_candidates)[:k]

    scores = scores or {f"embed C{i}": float(i) for i in range(1, n_candidates + 1)}   # later chunks score higher
    monkeypatch.setattr(search, "search_hybrid", fake_hybrid)
    monkeypatch.setattr(rerank, "get_reranker", lambda key=rerank.DEFAULT_RERANKER: FakeModel(scores))
    return calls


def test_reranks_the_top_depth_fused_candidates_and_returns_k(monkeypatch):
    calls = wire(monkeypatch)
    out = search.search_reranked("q", k=3, ticker="MSFT", fiscal_year=2024, item="7", depth=10)
    assert calls["hybrid"] == ("q", 10, "MSFT", 2024, "7")           # depth, not k, is asked of the fuser
    assert [r["chunk_id"] for r in out] == ["C10", "C9", "C8"]       # best scores among the 10, cut to k
    assert [r["fused_rank"] for r in out] == [10, 9, 8]


def test_default_depth_is_30(monkeypatch):
    calls = wire(monkeypatch)
    search.search_reranked("q")
    assert calls["hybrid"][1] == search.RERANK_DEPTH == 30


def test_timings_cover_every_rerank_stage_and_total_includes_them(monkeypatch):
    wire(monkeypatch)
    timings = {}
    search.search_reranked("q", timings=timings)
    assert {"total", "model_load", "rerank_tokenize", "rerank_predict"} <= set(timings)
    parts = timings["model_load"] + timings["rerank_tokenize"] + timings["rerank_predict"]
    assert timings["total"] >= parts


def test_works_without_a_timings_dict(monkeypatch):
    wire(monkeypatch)
    assert len(search.search_reranked("q", k=2)) == 2


def test_no_fused_candidates_gives_no_results(monkeypatch):
    wire(monkeypatch, n_candidates=0, scores={})
    assert search.search_reranked("q") == []

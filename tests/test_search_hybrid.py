"""search_hybrid wiring, with both retrievers faked: no database, no model."""
from filing_agent import search


def rows(*ids):
    return [{"chunk_id": i} for i in ids]


def fake_retrievers(monkeypatch, dense_ids, keyword_ids):
    calls = {}

    def fake_dense(question, k, ticker, fiscal_year, item, **kwargs):
        calls["dense"] = (question, k, ticker, fiscal_year, item)
        calls["dense_kwargs"] = kwargs
        return rows(*dense_ids)

    def fake_keyword(question, k, ticker, fiscal_year, item, **kwargs):
        calls["keyword"] = (question, k, ticker, fiscal_year, item)
        calls["keyword_kwargs"] = kwargs
        return rows(*keyword_ids)

    monkeypatch.setattr(search, "search_dense", fake_dense)
    monkeypatch.setattr(search, "search_keyword", fake_keyword)
    return calls


def test_both_retrievers_get_the_same_filters_and_candidate_depth(monkeypatch):
    calls = fake_retrievers(monkeypatch, ["A", "B"], ["B", "C"])
    search.search_hybrid("a question", k=10, ticker="MSFT", fiscal_year=2024, item="7")
    expected = ("a question", search.CANDIDATES, "MSFT", 2024, "7")
    assert calls["dense"] == calls["keyword"] == expected


def test_result_is_the_fusion_of_both_lists_cut_to_k(monkeypatch):
    fake_retrievers(monkeypatch, ["A", "B", "C"], ["B", "D"])
    out = search.search_hybrid("q", k=2)
    assert [r["chunk_id"] for r in out] == ["B", "A"]      # B is in both lists
    assert out[0]["ranks"] == {"dense": 2, "keyword": 1}


def test_works_when_keyword_search_finds_nothing(monkeypatch):
    fake_retrievers(monkeypatch, ["A", "B"], [])
    assert [r["chunk_id"] for r in search.search_hybrid("what is the")] == ["A", "B"]


def test_the_timings_dict_reaches_both_retrievers_and_the_fusion_is_timed(monkeypatch):
    calls = fake_retrievers(monkeypatch, ["A"], ["B"])
    timings = {}
    search.search_hybrid("q", timings=timings)
    assert calls["dense_kwargs"]["timings"] is timings
    assert calls["keyword_kwargs"]["timings"] is timings
    assert "fuse" in timings

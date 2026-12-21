import pytest
from filing_agent.fusion import RRF_K, fuse_rrf


def rows(*ids):
    return [{"chunk_id": i, "text": f"text of {i}"} for i in ids]


def test_hand_computed_example():
    dense = rows("A", "B", "C", "D")
    keyword = rows("B", "E", "A")
    out = fuse_rrf({"dense": dense, "keyword": keyword})
    assert [r["chunk_id"] for r in out] == ["B", "A", "E", "C", "D"]
    score = {r["chunk_id"]: r["rrf_score"] for r in out}
    assert score["B"] == pytest.approx(1 / 62 + 1 / 61)
    assert score["A"] == pytest.approx(1 / 61 + 1 / 63)
    assert score["E"] == pytest.approx(1 / 62)
    assert score["C"] == pytest.approx(1 / 63)
    assert score["D"] == pytest.approx(1 / 64)


def test_ranks_show_where_each_chunk_came_from():
    out = {r["chunk_id"]: r for r in fuse_rrf({"dense": rows("A", "B"), "keyword": rows("B", "C")})}
    assert out["B"]["ranks"] == {"dense": 2, "keyword": 1}
    assert out["A"]["ranks"] == {"dense": 1, "keyword": None}
    assert out["C"]["ranks"] == {"dense": None, "keyword": 2}


def test_an_empty_list_leaves_the_other_order_unchanged():
    out = fuse_rrf({"dense": rows("A", "B", "C"), "keyword": []})
    assert [r["chunk_id"] for r in out] == ["A", "B", "C"]


def test_all_lists_empty():
    assert fuse_rrf({"dense": [], "keyword": []}) == []


def test_ties_are_broken_the_same_way_every_time():
    # A and C both score 1/61 + 1/63; best ranks are both 1, so chunk_id decides
    out = fuse_rrf({"dense": rows("A", "B", "C"), "keyword": rows("C", "D", "A")})
    assert out[0]["rrf_score"] == out[1]["rrf_score"]
    assert [r["chunk_id"] for r in out[:2]] == ["A", "C"]


def test_top_n_truncates():
    out = fuse_rrf({"dense": rows("A", "B", "C"), "keyword": rows("C", "B", "A")}, top_n=2)
    assert len(out) == 2


def test_a_chunk_repeated_inside_one_list_counts_once():
    out = fuse_rrf({"dense": rows("A", "A", "B")})
    assert out[0]["rrf_score"] == pytest.approx(1 / 61)
    assert {r["chunk_id"] for r in out} == {"A", "B"}


def test_keeps_chunk_fields_and_drops_retriever_scores():
    dense = [{"chunk_id": "A", "text": "hello", "similarity": 0.9}]
    keyword = [{"chunk_id": "A", "text": "hello", "score": 0.05}]
    (row,) = fuse_rrf({"dense": dense, "keyword": keyword})
    assert row["text"] == "hello"
    assert "similarity" not in row and "score" not in row


def test_constant_is_the_standard_60():
    assert RRF_K == 60
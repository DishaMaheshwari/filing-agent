"""Embedding tests. No database, no network: a fake model records what it is asked to encode."""

import numpy as np
import pytest

from filing_agent import embed
from filing_agent.ingest import embeddings


class FakeModel:
    """Records every text passed to encode(); returns unit vectors."""

    def __init__(self):
        self.seen = []

    def encode(self, texts, **kwargs):
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        self.seen += batch
        out = np.ones((len(batch), 768), dtype=np.float32) / np.sqrt(768)
        return out[0] if single else out


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(embed, "get_model", lambda: model)
    return model


def test_query_gets_the_instruction_prefix(fake_model):
    embed.embed_query("What are NVIDIA's export risks?")
    assert fake_model.seen == [embed.QUERY_PREFIX + "What are NVIDIA's export risks?"]
    assert embed.QUERY_PREFIX == "Represent this sentence for searching relevant passages: "


def test_documents_never_get_the_prefix(fake_model):
    embed.embed_documents(["MSFT FY2024 10-K, Item 7: revenue grew", "another chunk"])
    assert fake_model.seen == ["MSFT FY2024 10-K, Item 7: revenue grew", "another chunk"]
    assert not any(t.startswith(embed.QUERY_PREFIX) for t in fake_model.seen)


def test_prefix_can_be_switched_off_for_experiments(fake_model):
    embed.embed_query("question", use_prefix=False)
    assert fake_model.seen == ["question"]


def test_text_hash_is_stable_and_sensitive_to_changes():
    assert embeddings.text_hash("abc") == embeddings.text_hash("abc")
    assert embeddings.text_hash("abc") != embeddings.text_hash("abd")
    assert len(embeddings.text_hash("abc")) == 64


class FakeConn:
    """Only what find_stale needs: execute(...).fetchall()."""

    def __init__(self, rows):
        self.rows = rows

    def execute(self, sql, params=None):
        return self

    def fetchall(self):
        return self.rows


def test_find_stale_picks_missing_changed_and_foreign_model_chunks():
    h = embeddings.text_hash
    model = embed.MODEL_ID
    rows = [
        # chunk_id, embed_text, embedding IS NULL, stored hash, stored model
        ("a", "fresh text", False, h("fresh text"), model),     # up to date: skipped
        ("b", "new text", True, None, None),                    # no vector yet
        ("c", "edited text", False, h("old text"), model),      # text changed since embedding
        ("d", "other model", False, h("other model"), "some/other-model"),   # different model
    ]
    todo = embeddings.find_stale(FakeConn(rows))
    assert [t[0] for t in todo] == ["b", "c", "d"]
    assert todo[1] == ("c", "edited text", h("edited text"))


def test_find_stale_is_empty_when_everything_is_embedded():
    h = embeddings.text_hash
    rows = [("a", "t1", False, h("t1"), embed.MODEL_ID), ("b", "t2", False, h("t2"), embed.MODEL_ID)]
    assert embeddings.find_stale(FakeConn(rows)) == []


def test_write_vectors_refuses_misaligned_input():
    todo = [("a", "t", "h"), ("b", "t", "h")]
    with pytest.raises(ValueError):
        embeddings.write_vectors(conn=None, todo=todo, vecs=np.zeros((1, 768), dtype=np.float32))


@pytest.mark.skipif(not embed.MODEL_DIR.exists(), reason="model not downloaded yet")
def test_real_model_shape_norm_and_relatedness():
    docs = embed.embed_documents([
        "NVIDIA is subject to U.S. export controls on advanced GPUs sold to China.",
        "The company leases office space under operating leases expiring through 2035.",
    ])
    q = embed.embed_query("How are export restrictions affecting chip sales?")
    assert docs.shape == (2, 768) and q.shape == (768,)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-4)
    assert docs[0] @ q > docs[1] @ q

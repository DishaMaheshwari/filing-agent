"""Tests for filing_agent.ingest.chunks (row building and the SQL contract).

No database and no tokenizer download: a word count stands in for the real tokenizer.
Writing to Postgres is covered by running `scripts/ingest.py --only chunks`.
"""
import re

import pytest

from filing_agent.ingest import chunking, chunks

BASE = 5_000


@pytest.fixture(autouse=True)
def word_tokens(monkeypatch):
    monkeypatch.setattr(chunking, "n_tokens", lambda t, special=False: len(t.split()) + (2 if special else 0))
    monkeypatch.setattr(chunking, "_splitters", {})


def make_section(n_paragraphs=8, **overrides) -> dict:
    paras = [" ".join(f"S{p}_{i} ends right here today." for i in range(24)) for p in range(n_paragraphs)]
    text = "ITEM 1A. RISK FACTORS\n" + "\n".join(paras)
    section = {"cik": "0000789019", "ticker": "MSFT", "fiscal_year": 2024,
               "accession": "0000950170-24-087843", "item": "1A", "char_start": BASE, "text": text}
    return {**section, **overrides}


class TestBuildRows:
    def test_one_row_per_chunk_with_every_field(self):
        rows = chunks.build_rows(make_section())
        assert len(rows) >= 3
        expected = {"chunk_id", "ticker", "cik", "fiscal_year", "form", "accession_no", "item",
                    "chunk_index", "char_start", "char_end", "text", "embed_text", "embed_tokens",
                    "has_table"}
        assert all(set(r) == expected for r in rows)

    def test_ids_and_indexes(self):
        rows = chunks.build_rows(make_section())
        assert [r["chunk_index"] for r in rows] == list(range(len(rows)))
        assert rows[0]["chunk_id"] == "0000950170-24-087843:1A:0000"
        assert len({r["chunk_id"] for r in rows}) == len(rows)

    def test_provenance_matches_the_section(self):
        for r in chunks.build_rows(make_section()):
            assert (r["ticker"], r["cik"], r["fiscal_year"], r["form"]) == ("MSFT", "0000789019", 2024, "10-K")
            assert r["accession_no"] == "0000950170-24-087843" and r["item"] == "1A"

    def test_header_goes_into_the_embedding_not_the_citation(self):
        header = "MSFT FY2024 10-K, Item 1A Risk Factors:\n"
        for r in chunks.build_rows(make_section()):
            assert r["embed_text"].startswith(header)
            assert "MSFT FY2024" not in r["text"]

    def test_embed_tokens_counts_header_body_and_special_tokens(self):
        for r in chunks.build_rows(make_section()):
            assert r["embed_tokens"] == len(r["embed_text"].split()) + 2

    def test_offsets_point_back_into_the_section(self):
        section = make_section()
        for r in chunks.build_rows(section):
            local = section["text"][r["char_start"] - BASE : r["char_end"] - BASE]
            assert local == r["text"]

    def test_empty_section_gives_no_rows(self):
        assert chunks.build_rows(make_section(text="")) == []


class TestSummary:
    def test_over_limit_is_counted_and_warned(self, caplog):
        rows = [{"accession_no": "a", "item": "1A", "has_table": False, "embed_tokens": t} for t in (300, 513, 600)]
        with caplog.at_level("WARNING"):
            summary = chunks.summarize("MSFT", rows)
        assert summary["over_limit"] == 2 and summary["chunks"] == 3
        assert "invisible to the embedder" in caplog.text

    def test_chunks_per_section_counts_by_ticker_year_item(self):
        rows = [{"ticker": "A", "fiscal_year": 2024, "item": "7"}] * 3 + [{"ticker": "A", "fiscal_year": 2024, "item": "1A"}]
        assert chunks.chunks_per_section(rows)[("A", 2024, "7")] == 3


class TestSchema:
    def test_the_citation_and_join_columns_exist(self):
        for col in ("chunk_id", "ticker", "cik", "fiscal_year", "form", "accession_no", "item",
                    "char_start", "char_end", "chunk_index", "text", "embed_text"):
            assert re.search(rf"^\s+{col}\s", chunks.SCHEMA_SQL, re.MULTILINE), col

    def test_chunks_are_tied_to_validated_sections(self):
        assert "REFERENCES filing_sections (cik, accession, item)" in chunks.SCHEMA_SQL
        assert "status = 'ok'" in chunks.SELECT_SECTIONS_SQL

    def test_rerun_replaces_rather_than_duplicates(self):
        executed = []

        class Cur:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def execute(self, sql, params=None): executed.append(("execute", sql.split()[0], params))
            def executemany(self, sql, rows): executed.append(("executemany", sql.split()[0], len(rows)))

        class Conn:
            def cursor(self): return Cur()

        rows = chunks.build_rows(make_section())
        assert chunks.upsert(Conn(), rows) == len(rows)
        assert executed[0][:2] == ("execute", "DELETE")                # old chunks go first
        assert executed[0][2] == ("0000789019", "0000950170-24-087843", "1A")
        assert executed[-1][:2] == ("executemany", "INSERT")

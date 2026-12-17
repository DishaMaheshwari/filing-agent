"""Tests for filing_agent.ingest.chunking.

Layer 1: synthetic sections, exact assertions. The tokenizer is replaced by a word count,
         so these run offline and fast.
Layer 2: invariants on the real cached MSFT 10-K with the real tokenizer (skipped when
         data/ or the tokenizer is unavailable).
"""
import pytest

from filing_agent.ingest import chunking
from filing_agent.ingest.chunking import (
    OVERLAP_TOKENS,
    TARGET_TOKENS,
    chunk_section,
    classify,
    make_blocks,
    make_header,
    make_units,
)

BASE = 1_000  # pretend the section starts 1,000 characters into the filing


def words(n: int, tag: str = "w") -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


@pytest.fixture
def word_tokens(monkeypatch):
    """One word = one token, and forget any semchunk splitters built with the real tokenizer."""
    monkeypatch.setattr(chunking, "n_tokens", lambda t, special=False: len(t.split()) + (2 if special else 0))
    monkeypatch.setattr(chunking, "_splitters", {})


def section(*lines: str) -> str:
    return "\n".join(lines)


def table(n_rows: int, header=("Year Ended", "2024 | 2023 | 2022", "(in millions)")) -> list[str]:
    return list(header) + [f"Row{i} | {words(8, f'v{i}_')} | 5%" for i in range(n_rows)]


# ================================================================ layer 1: synthetic

class TestUnits:
    def test_classify(self):
        assert classify("•") == "bullet"
        assert classify("28") == "furniture"
        assert classify("PART II") == "furniture"
        assert classify("Item 1A") == "furniture"
        assert classify("Revenue | $60,922 | $26,974 | Up 126%") == "row"
        assert classify("GENERAL RISKS") == "heading"
        assert classify("We depend on a limited number of suppliers for key components.") == "body"

    def test_running_page_headers_are_furniture(self):
        assert classify("Table of Contents") == "furniture"
        assert classify("Index to Financial Statements") == "furniture"

    def test_bullet_in_its_own_cell_is_prose_not_a_table_row(self):
        assert classify("• | we do not continue to develop and release new products") == "body"
        assert classify("* | Includes stock-based compensation") == "body"

    def test_offsets_are_exact(self):
        text = "First line\n\n   indented line  \r\n28\nlast line"
        units = make_units(text, BASE)
        assert [u.text for u in units] == ["First line", "indented line", "28", "last line"]
        for u in units:
            assert text[u.start - BASE : u.end - BASE] == u.text


@pytest.mark.usefixtures("word_tokens")
class TestProse:
    def test_furniture_is_cited_but_not_embedded(self):
        text = section(words(40, "a") + ".", "28", "PART I", "Item 1A", words(40, "b") + ".")
        (chunk,) = chunk_section(text, BASE)
        assert "PART I" in chunk.text                     # inside the span: the slice is exact
        assert "PART I" not in chunk.embed_body           # but never embedded
        assert chunk.embed_body.startswith("a0") and chunk.embed_body.endswith("b39.")
        assert not chunk.has_table

    def test_heading_stays_with_its_paragraph(self):
        paras = [words(120, f"p{i}_") + "." for i in range(8)]
        lines = paras[:3] + ["GENERAL RISKS"] + paras[3:]
        chunks = chunk_section(section(*lines), BASE)
        holder = next(c for c in chunks if "GENERAL RISKS" in c.embed_body)
        assert "p3_0" in holder.embed_body                # the next paragraph's first word

    def test_oversized_paragraph_is_split_without_losing_text(self):
        para = " ".join(f"Sentence number {i} is right here today." for i in range(150))  # 900 words
        chunks = chunk_section(section(para), BASE)
        assert len(chunks) >= 3
        assert all(c.tokens <= TARGET_TOKENS + OVERLAP_TOKENS for c in chunks)
        assert chunks[0].char_start == BASE and chunks[-1].char_end == BASE + len(para)  # nothing lost
        starts = [c.char_start for c in chunks]
        assert starts == sorted(starts)
        for a, b in zip(chunks, chunks[1:]):
            assert b.char_start <= a.char_end             # consecutive chunks touch or overlap: no gap


@pytest.mark.usefixtures("word_tokens")
class TestTables:
    def test_header_lines_join_the_table_block(self):
        units = make_units(section(*table(3)), BASE)
        (block,) = make_blocks(units)
        assert block.kind == "table" and block.n_header == 3
        assert [u.text for u in block.units[:3]] == ["Year Ended", "2024 | 2023 | 2022", "(in millions)"]

    def test_page_header_is_not_taken_as_a_caption(self):
        (block,) = make_blocks(make_units(section("Table of Contents", *table(2)), BASE))
        assert block.n_header == 3
        assert all(u.text != "Table of Contents" for u in block.units)

    def test_table_without_figures_has_no_column_header(self):
        lines = ["Creative ARR | Annual value of Creative Cloud", "Document Cloud ARR | Annual value of Document Cloud"]
        (block,) = make_blocks(make_units(section(*lines), BASE))
        assert block.n_header == 0

    def test_one_row_layout_table_is_not_flagged_as_a_table(self):
        (chunk,) = chunk_section(section("ITEM 1A. | RISK FACTORS", words(40) + "."), BASE)
        assert not chunk.has_table

    def test_short_line_between_rows_stays_in_the_table(self):
        lines = ["A | 1 | 2", "($ in millions)", "B | 3 | 4"]
        (block,) = make_blocks(make_units(section(*lines), BASE))
        assert block.kind == "table" and len(block.units) == 3

    def test_table_is_not_cut_from_its_header(self):
        prose = [words(110, f"p{i}_") + "." for i in range(3)]          # 330 words: nearly a full chunk
        chunks = chunk_section(section(*prose, *table(2)), BASE)
        holder = next(c for c in chunks if "Row0 |" in c.text)
        assert "Year Ended" in holder.text and "(in millions)" in holder.text
        assert holder.has_table
        assert not chunks[0].has_table

    def test_oversized_table_repeats_header_in_every_piece(self):
        lines = table(60)                                                  # about 600 words
        chunks = chunk_section(section(*lines), BASE)
        assert len(chunks) >= 2
        for c in chunks:
            assert c.has_table
            assert c.embed_body.startswith("Year Ended\n2024 | 2023 | 2022\n(in millions)")
            assert c.tokens <= TARGET_TOKENS
        assert "Year Ended" in chunks[0].text and "Year Ended" not in chunks[1].text  # cited text stays a slice
        for i in range(60):                                               # every row exactly once
            assert sum(f"Row{i} |" in c.text for c in chunks) == 1


@pytest.mark.usefixtures("word_tokens")
class TestHeaderAndOverlap:
    def test_header_line(self):
        assert make_header("MSFT", 2025, "1A") == "MSFT FY2025 10-K, Item 1A Risk Factors:\n"
        assert make_header("NVDA", 2024, "7") == "NVDA FY2024 10-K, Item 7 Management's Discussion and Analysis:\n"
        assert make_header("X", 2024, "9") == "X FY2024 10-K, Item 9:\n"       # unknown item: no stray space

    def _prose(self, n_paragraphs=8, size=120):
        return [" ".join(f"Sentence{p}_{i} ends right here today." for i in range(size // 5)) for p in range(n_paragraphs)]

    def test_next_chunk_starts_with_the_end_of_the_previous_one(self):
        chunks = chunk_section(section(*self._prose()), BASE)
        assert len(chunks) >= 3
        for a, b in zip(chunks, chunks[1:]):
            assert b.char_start < a.char_end                       # the spans overlap
            shared = a.text[b.char_start - a.char_start:]          # exactly the overlapping text
            assert b.text.startswith(shared)
            assert 0 < len(shared.split()) <= OVERLAP_TOKENS
            assert a.embed_body.endswith(shared) and b.embed_body.startswith(shared)

    def test_overlap_comes_on_top_of_the_budget_not_out_of_it(self):
        chunks = chunk_section(section(*self._prose()), BASE)
        assert all(c.tokens <= TARGET_TOKENS + OVERLAP_TOKENS for c in chunks)
        # two whole 120-word paragraphs fill a chunk (240); a chunk that is bigger than that
        # got its extra tokens from the overlap, on top of the budget
        assert max(c.tokens for c in chunks) > 240

    def test_first_chunk_has_no_overlap_and_chunks_stay_in_order(self):
        chunks = chunk_section(section(*self._prose()), BASE)
        assert chunks[0].char_start == BASE
        starts = [c.char_start for c in chunks]
        assert starts == sorted(starts) and len(set(starts)) == len(starts)

    def test_a_table_is_never_repeated_as_overlap(self):
        lines = [words(110, "p") + "."] * 1 + table(60) + [words(110, "q") + "."]
        chunks = chunk_section(section(*lines), BASE)
        for a, b in zip(chunks, chunks[1:]):
            if a.has_table:
                assert b.char_start >= a.char_end              # nothing from a table is repeated


# ================================================================ layer 2: real filing

@pytest.fixture(scope="module")
def real_tokenizer():
    try:
        chunking.n_tokens("probe")
    except Exception as e:  # no network and no cached tokenizer
        pytest.skip(f"tokenizer unavailable: {e}")


@pytest.mark.parametrize("item", ["1A", "7"])
def test_real_msft_sections_chunk_cleanly(item, msft_text, msft_sections, real_tokenizer):
    sec = msft_sections[item]
    assert sec is not None
    chunks = chunk_section(sec.text, sec.char_start)
    assert len(chunks) > 20
    for c in chunks:
        assert msft_text[c.char_start : c.char_end] == c.text        # the citation test
        assert c.tokens <= 450                                       # room left for the header
        assert sec.char_start <= c.char_start and c.char_end <= sec.char_end
    starts = [c.char_start for c in chunks]
    assert starts == sorted(starts)


def test_real_tokenizer_loads_from_disk_without_any_network(monkeypatch):
    """After the one-time download, chunking must never contact Hugging Face."""
    import socket
    if not chunking.TOKENIZER_DIR.exists():
        pytest.skip("tokenizer not saved locally yet (run any chunking once)")
    from transformers import AutoTokenizer  # noqa: F401  (heavy imports need a working socket module)

    def no_network(*a, **k):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(chunking, "_tok", None)                       # force a fresh load
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    assert chunking.n_tokens("The company depends on a limited number of suppliers.") == 10

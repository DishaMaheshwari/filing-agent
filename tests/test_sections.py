"""Tests for filing_agent.ingest.sections.

Layer 1: tiny synthetic inputs, exact assertions, no data files needed.
Layer 2: invariants on the real cached MSFT 10-K (skipped when data/ is absent).
         Properties that survive reformatting, not full-text snapshots.
"""
import re

import pytest

from filing_agent.ingest.sections import (
    EXPECTED_HEADING,
    ITEM_RE,
    LENGTH_BOUNDS,
    Section,
    build_section_rows,
    extract_from_text,
    extract_sections,
    find_headings,
    html_to_txt,
    validate_section,
)


# =========================================================================== helpers

def filler(n: int, word: str = "lorem ") -> str:
    """~n characters of body text that can never look like an 'Item X' heading."""
    return (word * (n // len(word) + 1))[:n]


def make_doc(body_1a: int = 6_000, body_7: int = 6_000) -> str:
    """A miniature 10-K as html_to_txt would emit it: table of contents first, then the
    real sections, each heading on its own line."""
    toc = (
        "Item 1A. Risk Factors\n\n20\n\n"
        "Item 1B. Unresolved Staff Comments\n\n25\n\n"
        "Item 7. Management's Discussion\n\n30\n\n"
        "Item 7A. Market Risk\n\n45\n\n"
        "Item 8. Financial Statements\n\n50\n\n"
    )
    return (
        "PART I\n\n" + toc
        + "Item 1A. Risk Factors\n" + filler(body_1a) + "\n\n"
        + "Item 1B. Unresolved Staff Comments\nNone.\n\n"
        + "Item 7. Management's Discussion\n" + filler(body_7) + "\n\n"
        + "Item 7A. Market Risk\nSome text.\n\n"
        + "Item 8. Financial Statements\nMore text.\n"
    )


# ================================================================ layer 1: html_to_txt

class TestHtmlToTxt:
    def test_elements_become_separate_lines(self):
        assert html_to_txt("<div><p>one</p><p>two</p></div>") == "one\ntwo"

    def test_script_and_style_removed(self):
        html = "<body><script>var x = 1;</script><style>p{color:red}</style><p>kept</p></body>"
        assert html_to_txt(html) == "kept"

    def test_hidden_inline_xbrl_header_removed(self):
        html = "<body><ix:header><ix:hidden>SECRET</ix:hidden></ix:header><p>visible</p></body>"
        out = html_to_txt(html)
        assert "SECRET" not in out
        assert out == "visible"

    def test_nbsp_and_runs_of_whitespace_collapsed(self):
        assert html_to_txt("<p>a\xa0\xa0 \t b</p>") == "a b"

    def test_three_or_more_blank_lines_collapse_to_one(self):
        out = html_to_txt("<p>a</p><p></p><p></p><p></p><p></p><p>b</p>")
        assert "\n\n\n" not in out
        assert out.startswith("a") and out.endswith("b")

    def test_lines_are_stripped_and_output_trimmed(self):
        out = html_to_txt("<p>   padded   </p>")
        assert out == "padded"

    def test_deterministic(self):
        html = "<body><p>Item 1A</p><p>x\xa0y</p></body>"
        assert html_to_txt(html) == html_to_txt(html)

    def test_accepts_bytes_like_the_cache_returns(self):
        assert html_to_txt(b"<p>bytes in</p>") == "bytes in"

    # ---- inline vs block: only block-level tags end a line --------------------------

    def test_inline_spans_do_not_split_words(self):
        # Real example from the MSFT filing: 'ITEM 1A. RIS' + 'K FACTORS'.
        assert html_to_txt("<p><span>ITEM 1A. RIS</span><span>K FACTORS</span></p>") == "ITEM 1A. RISK FACTORS"

    def test_inline_elements_keep_their_surrounding_spaces(self):
        assert html_to_txt("<p>one <b>two</b> three</p>") == "one two three"

    def test_inline_xbrl_tags_do_not_break_lines(self):
        html = "<p>Revenue was $<ix:nonfraction>64,696</ix:nonfraction> million</p>"
        assert html_to_txt(html) == "Revenue was $64,696 million"

    def test_newline_inside_source_text_becomes_a_space(self):
        assert html_to_txt("<p>hello\n      world</p>") == "hello world"

    def test_br_ends_a_line(self):
        assert html_to_txt("<p>a<br>b</p>") == "a\nb"

    def test_head_and_title_are_not_part_of_the_text(self):
        assert html_to_txt("<html><head><title>T</title></head><body><p>x</p></body></html>") == "x"

    # ---- tables: one line per row, cells joined with ' | ' ---------------------------

    def test_table_row_becomes_one_line(self):
        html = "<table><tr><td>Revenue</td><td>1,000</td><td>900</td></tr></table>"
        assert html_to_txt(html) == "Revenue | 1,000 | 900"

    def test_each_table_row_is_its_own_line(self):
        html = ("<table><tr><th>Year</th><th>2025</th></tr>"
                "<tr><td>Revenue</td><td>1,000</td></tr></table>")
        assert html_to_txt(html) == "Year | 2025\nRevenue | 1,000"

    def test_empty_cells_are_dropped(self):
        html = "<table><tr><td>A</td><td></td><td> </td><td>B</td></tr></table>"
        assert html_to_txt(html) == "A | B"

    def test_lone_currency_cell_attaches_to_the_next_cell(self):
        html = ("<table><tr><td>Product</td><td>$</td><td>64,696</td>"
                "<td>$</td><td>63,946</td></tr></table>")
        assert html_to_txt(html) == "Product | $64,696 | $63,946"

    def test_lone_closing_paren_and_percent_attach_to_the_previous_cell(self):
        html = "<table><tr><td>Change</td><td>(5</td><td>)</td><td>12</td><td>%</td></tr></table>"
        assert html_to_txt(html) == "Change | (5) | 12%"

    def test_single_cell_layout_row_is_plain_text_and_keeps_its_paragraphs(self):
        html = "<table><tr><td><p>one</p><p>two</p></td></tr></table>"
        assert html_to_txt(html) == "one\ntwo"

    def test_nested_table_inside_a_cell_is_flattened_into_the_cell(self):
        html = ("<table><tr><td>Outer</td><td><table><tr><td>x</td><td>y</td></tr></table></td></tr></table>")
        assert html_to_txt(html) == "Outer | x | y"

    def test_text_before_and_after_a_table_stays_on_its_own_lines(self):
        html = "<p>before</p><table><tr><td>a</td><td>b</td></tr></table><p>after</p>"
        assert html_to_txt(html) == "before\na | b\nafter"


# =============================================================== layer 1: find_headings

class TestFindHeadings:
    def test_returns_uppercased_id_and_line_offset(self):
        text = "intro\nItem 1a. Risk\nbody\n"
        assert find_headings(text) == [("1A", text.index("Item 1a"))]

    def test_7_and_7a_are_different_items(self):
        ids = [i for i, _ in find_headings("Item 7. A\nItem 7A. B\n")]
        assert ids == ["7", "7A"]

    def test_case_insensitive(self):
        assert [i for i, _ in find_headings("ITEM 1A.\nitem 1b.\n")] == ["1A", "1B"]

    def test_mid_line_mentions_are_not_headings(self):
        assert find_headings("as described in Item 7 of this report\n") == []

    def test_plural_items_is_not_a_heading(self):
        assert find_headings("Items 1 and 2\n") == []

    def test_leading_whitespace_allowed(self):
        assert [i for i, _ in find_headings("   Item 8. Financials\n")] == ["8"]

    def test_no_space_after_item_is_not_a_heading(self):
        assert find_headings("Item7. nope\n") == []

    def test_empty_text(self):
        assert find_headings("") == []


# ========================================================= layer 1: extract_from_text

class TestExtractFromText:
    def test_table_of_contents_loses_to_the_body(self):
        text = make_doc()
        sec = extract_from_text(text)["1A"]
        toc_1a = text.index("Item 1A")
        assert sec.char_start > toc_1a                      # not the TOC entry
        assert len(sec.text) > 5_000

    def test_1a_ends_at_next_different_item(self):
        text = make_doc()
        sec = extract_from_text(text)["1A"]
        assert text[sec.char_end:].startswith("Item 1B")
        assert "Item 1B" not in sec.text

    def test_7_ends_at_7a_not_at_8(self):
        text = make_doc()
        sec = extract_from_text(text)["7"]
        assert text[sec.char_end:].startswith("Item 7A")

    def test_repeated_same_item_headings_do_not_end_the_section(self):
        # 10-Ks repeat a running page header like "Item 1A" on every page.
        body = "Item 1A. Risk Factors\n" + filler(3_000) + "\nItem 1A\n" + filler(3_000)
        text = body + "\nItem 1B. Unresolved\nNone.\n"
        sec = extract_from_text(text, wanted=("1A",))["1A"]
        assert sec.text.count("Item 1A") == 2
        assert text[sec.char_end:].startswith("Item 1B")

    def test_offsets_slice_back_to_the_text(self):
        text = make_doc()
        for sec in extract_from_text(text).values():
            assert text[sec.char_start:sec.char_end] == sec.text

    def test_item_is_recorded_on_the_section(self):
        out = extract_from_text(make_doc())
        assert out["1A"].item == "1A"
        assert out["7"].item == "7"

    def test_missing_item_is_none_and_others_still_found(self):
        text = "Item 1A. Risk\n" + filler(100) + "\nItem 1B. Next\nx\n"
        out = extract_from_text(text)
        assert out["7"] is None
        assert out["1A"] is not None

    def test_empty_text_gives_none_for_every_item(self):
        assert extract_from_text("") == {"1A": None, "7": None}

    def test_wanted_parameter_selects_items(self):
        out = extract_from_text(make_doc(), wanted=("7",))
        assert list(out) == ["7"]

    def test_last_item_with_no_following_heading_runs_to_end_of_text(self):
        text = "Item 7. MD&A\n" + filler(100)
        sec = extract_from_text(text, wanted=("7",))["7"]
        assert sec.char_end == len(text)

    def test_inline_cross_reference_link_does_not_truncate_a_section(self):
        # HTML-level version of the cross-reference problem: because the link is inline,
        # its text stays inside the sentence and never starts a line.
        html = (
            "<body><p>Item 7. Management's Discussion</p>"
            "<p>" + filler(8_000) + "</p>"
            '<p>For details see <a href="#a">Item 1A. Risk Factors</a> in this report.</p>'
            "<p>" + filler(8_000) + "</p>"
            "<p>Item 7A. Market Risk</p><p>x</p></body>"
        )
        text = html_to_txt(html)
        sec = extract_sections(html, wanted=("7",))["7"]
        assert text[sec.char_end:].startswith("Item 7A")

    def test_extract_sections_html_in_sections_out(self):
        html = ("<body><p>Item 1A. Risk Factors</p><p>" + filler(60)
                + "</p><p>Item 1B. Unresolved</p><p>None</p></body>")
        sec = extract_sections(html, wanted=("1A",))["1A"]
        assert sec.text.startswith("Item 1A. Risk Factors")
        assert "Unresolved" not in sec.text

    def test_bare_item_line_is_not_a_heading(self):
        # link text and repeated page headers: "Item 1A" alone on a line
        assert find_headings("Item 1A\nItem 7\nItem 1B, 1C\n") == []

    def test_real_heading_shapes_are_still_headings(self):
        text = "Item 1A. Risk Factors\nITEM 7 MANAGEMENT'S\nItem 8: Financial\nItem 9A - Controls\nItem 2 | Properties\n"
        assert [i for i, _ in find_headings(text)] == ["1A", "7", "8", "9A", "2"]

    def test_cross_reference_with_lowercase_text_is_not_a_heading(self):
        assert find_headings("Item 1A of this report discusses risks\nsee Item 7A, Market Risk\n") == []

    def test_page_header_before_the_real_heading_is_not_part_of_the_section(self):
        text = ("Item 7\nITEM 7. MANAGEMENT'S DISCUSSION\n" + filler(8_000)
                + "\nPART II\nItem 7A\nITEM 7A. MARKET RISK\nx\n")
        sec = extract_from_text(text, wanted=("7",))["7"]
        assert sec.text.startswith("ITEM 7. MANAGEMENT")

    def test_cross_reference_on_its_own_line_does_not_truncate_a_section(self):
        text = (
            "Item 7. Management's Discussion\n" + filler(8_000)
            + "\nItem 1A\n"                         # link text, e.g. <a>Item 1A</a>
            + filler(8_000) + "\nItem 7A. Market Risk\nx\n"
        )
        sec = extract_from_text(text, wanted=("7",))["7"]
        assert text[sec.char_end:].startswith("Item 7A")


# ============================================================= layer 1: validate_section

class TestValidateSection:
    def test_ok(self):
        text = make_doc()
        for sec in extract_from_text(text).values():
            assert validate_section(sec, text) == ("ok", None)

    def test_bad_start_heading(self):
        text = make_doc()
        sec = Section("1A", "Risk Factors without a heading\n" + filler(6_000), 0, 10)
        assert validate_section(sec, text) == ("failed", "bad_start_heading")

    def test_start_heading_for_7_must_not_accept_7a(self):
        text = make_doc()
        sec = Section("7", "Item 7A. Market Risk\n" + filler(6_000), 0, 10)
        assert validate_section(sec, text) == ("failed", "bad_start_heading")

    def test_too_short(self):
        text = make_doc(body_1a=100)
        sec = extract_from_text(text)["1A"]
        assert validate_section(sec, text) == ("failed", "too_short")

    def test_too_long(self):
        _, high = LENGTH_BOUNDS["1A"]
        text = make_doc(body_1a=high + 1_000)
        sec = extract_from_text(text)["1A"]
        assert validate_section(sec, text) == ("failed", "too_long")

    def test_length_bounds_are_inclusive_at_the_low_end(self):
        low, _ = LENGTH_BOUNDS["1A"]
        heading = "Item 1A. Risk Factors\n"
        sec_text = heading + filler(low - len(heading))
        assert len(sec_text) == low
        text = sec_text + "\nItem 1B. Next\nx\n"
        sec = Section("1A", sec_text, 0, len(sec_text) + 1)
        assert validate_section(sec, text) == ("ok", None)

    def test_contains_next_heading(self):
        text = make_doc()
        sec_text = ("Item 1A. Risk Factors\n" + filler(3_000)
                    + "\nItem 7. Oops\n" + filler(3_000))
        sec = Section("1A", sec_text, 0, len(sec_text))
        assert validate_section(sec, text) == ("failed", "contains_next_heading")

    def test_no_end_boundary_when_section_runs_to_end_of_document(self):
        text = "Item 1A. Risk Factors\n" + filler(6_000)
        sec = extract_from_text(text, wanted=("1A",))["1A"]
        assert validate_section(sec, text) == ("failed", "no_end_boundary")

    def test_no_end_boundary_when_cut_is_not_at_an_item_heading(self):
        text = make_doc()
        good = extract_from_text(text)["1A"]
        cut_early = Section("1A", good.text[:-50], good.char_start, good.char_end - 50)
        assert validate_section(cut_early, text) == ("failed", "no_end_boundary")


# ======================================================== layer 1: build_section_rows

class TestBuildSectionRows:
    BASE = {"cik": "0000000001", "ticker": "TEST", "accession": "0000000000-00-000001"}

    def test_one_row_per_wanted_item_even_when_missing(self):
        text = "Item 1A. Risk\n" + filler(100) + "\nItem 1B. Next\nx\n"
        rows = build_section_rows(self.BASE, text, extract_from_text(text))
        assert [r["item"] for r in rows] == ["1A", "7"]

    def test_missing_item_row_is_failed_not_found(self):
        rows = build_section_rows(self.BASE, "nothing here", extract_from_text("nothing here"))
        for r in rows:
            assert r["status"] == "failed"
            assert r["fail_reason"] == "not_found"
            assert r["text"] is None and r["char_count"] == 0
            assert r["char_start"] is None and r["char_end"] is None

    def test_ok_row_carries_text_offsets_and_base_fields(self):
        text = make_doc()
        rows = {r["item"]: r for r in build_section_rows(self.BASE, text, extract_from_text(text))}
        r = rows["1A"]
        assert r["status"] == "ok" and r["fail_reason"] is None
        assert r["char_count"] == len(r["text"])
        assert text[r["char_start"]:r["char_end"]] == r["text"]
        assert r["ticker"] == "TEST"

    def test_failed_validation_row_keeps_the_text_and_reason(self):
        text = make_doc(body_1a=100)
        rows = {r["item"]: r for r in build_section_rows(self.BASE, text, extract_from_text(text))}
        assert rows["1A"]["status"] == "failed"
        assert rows["1A"]["fail_reason"] == "too_short"
        assert rows["1A"]["text"] is not None


# ========================================================== layer 2: real MSFT 10-K

class TestRealFilingText:
    def test_no_leftovers_from_conversion(self, msft_text):
        assert "\xa0" not in msft_text
        assert "\n\n\n" not in msft_text
        assert "ix:header" not in msft_text.lower()
        assert msft_text == msft_text.strip()

    def test_every_line_is_stripped_with_single_spaces(self, msft_text):
        bad = [ln for ln in msft_text.splitlines() if ln != ln.strip() or "  " in ln]
        assert bad == [], f"{len(bad)} lines with stray whitespace, e.g. {bad[:3]!r}"

    def test_conversion_is_deterministic(self, msft_html, msft_text):
        # The offsets stored in the database rely on this.
        assert html_to_txt(msft_html) == msft_text


@pytest.mark.parametrize("item,next_item", [("1A", "1B"), ("7", "7A")])
class TestRealFilingSections:
    def test_found(self, msft_sections, item, next_item):
        assert msft_sections[item] is not None

    def test_passes_validation(self, msft_sections, msft_text, item, next_item):
        assert validate_section(msft_sections[item], msft_text) == ("ok", None)

    def test_offsets_round_trip_to_the_text(self, msft_sections, msft_text, item, next_item):
        sec = msft_sections[item]
        assert msft_text[sec.char_start:sec.char_end] == sec.text

    def test_starts_with_its_own_heading(self, msft_sections, item, next_item):
        assert EXPECTED_HEADING[item].match(msft_sections[item].text)

    def test_ends_exactly_where_the_next_item_begins(self, msft_sections, msft_text, item, next_item):
        sec = msft_sections[item]
        assert ITEM_RE.match(msft_text, sec.char_end)
        assert find_headings(msft_text[sec.char_end:])[0][0] == next_item

    def test_contains_only_headings_of_its_own_item(self, msft_sections, item, next_item):
        assert {i for i, _ in find_headings(msft_sections[item].text)} == {item}

    def test_length_within_bounds(self, msft_sections, item, next_item):
        low, high = LENGTH_BOUNDS[item]
        assert low <= len(msft_sections[item].text) <= high

    def test_is_the_body_not_the_table_of_contents(self, msft_sections, msft_text, item, next_item):
        first_heading_for_item = next(off for i, off in find_headings(msft_text) if i == item)
        assert msft_sections[item].char_start > first_heading_for_item


class TestRealFilingContent:
    """Content checks: right text in the right section, neighbouring items kept out."""

    def test_1a_has_risk_language_and_stops_before_1b(self, msft_sections):
        text = msft_sections["1A"].text
        assert "Our operations and financial results are subject to various risks" in text
        assert not re.search(r"ITEM\s+1B\.", text)

    def test_7_has_mdna_intro_and_stops_before_7a(self, msft_sections):
        text = msft_sections["7"].text
        assert "The following Management" in text
        assert not re.search(r"ITEM\s+7A\.", text)

    def test_sections_do_not_overlap(self, msft_sections):
        a, b = msft_sections["1A"], msft_sections["7"]
        assert a.char_end <= b.char_start

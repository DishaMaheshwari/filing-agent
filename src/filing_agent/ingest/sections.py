"""Block 3: parse 10-K sections (Item 1A Risk Factors, Item 7 MD&A) for chunking.

Layout of this file:
  * parsing   - html_to_txt, find_headings, extract_from_text / extract_sections
                (pure functions: no network, no database; testable on a saved file)
  * validation - validate_section proves an extracted section is plausible
  * loading   - schema, row building and upsert into the filing_sections table

Offsets (char_start / char_end) index into html_to_txt(<the cached HTML>). The
conversion is deterministic, so a citation can always be rebuilt from the cached
filing in data/raw/filings/<accession>.htm.
"""

import logging
import re
from dataclasses import dataclass
from datetime import date

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning 
import warnings

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

from filing_agent.ingest.edgar import fetch_filing_html, list_filings

log = logging.getLogger(__name__)

ITEM_RE = re.compile(r"^[ \t]*item[ \t]+(\d+[a-c]?)\b", re.IGNORECASE | re.MULTILINE)

WANTED = ("1A", "7")

# Validation: the heading a section must start with, and sane length bounds in
# characters. Starting values; tune them after reading real MSFT output.
EXPECTED_HEADING = {
    "1A": re.compile(r"item[ \t]+1a\b", re.IGNORECASE),
    "7": re.compile(r"item[ \t]+7\b", re.IGNORECASE),  # \b stops it matching "Item 7A"
}
LENGTH_BOUNDS = {"1A": (5_000, 250_000), "7": (5_000, 250_000)}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS filing_sections (
    cik          text    NOT NULL,
    ticker       text    NOT NULL,
    fiscal_year  integer NOT NULL,
    period_end   date    NOT NULL,
    accession    text    NOT NULL,   -- joins to financials.accession
    filed_date   date    NOT NULL,
    item         text    NOT NULL,   -- '1A' or '7'
    text         text,               -- NULL when the item was not found
    char_count   integer NOT NULL,
    char_start   integer,            -- offsets into html_to_txt(cached HTML)
    char_end     integer,
    source_url   text    NOT NULL,
    status       text    NOT NULL,   -- 'ok' or 'failed'
    fail_reason  text,
    PRIMARY KEY (cik, accession, item)
);
"""

UPSERT_SQL = """
INSERT INTO filing_sections (
    cik, ticker, fiscal_year, period_end, accession, filed_date, item, text,
    char_count, char_start, char_end, source_url, status, fail_reason)
VALUES (
    %(cik)s, %(ticker)s, %(fiscal_year)s, %(period_end)s, %(accession)s, %(filed_date)s,
    %(item)s, %(text)s, %(char_count)s, %(char_start)s, %(char_end)s, %(source_url)s,
    %(status)s, %(fail_reason)s)
ON CONFLICT (cik, accession, item)
DO UPDATE SET
    ticker      = EXCLUDED.ticker,
    fiscal_year = EXCLUDED.fiscal_year,
    period_end  = EXCLUDED.period_end,
    filed_date  = EXCLUDED.filed_date,
    text        = EXCLUDED.text,
    char_count  = EXCLUDED.char_count,
    char_start  = EXCLUDED.char_start,
    char_end    = EXCLUDED.char_end,
    source_url  = EXCLUDED.source_url,
    status      = EXCLUDED.status,
    fail_reason = EXCLUDED.fail_reason
"""


@dataclass
class Section:
    item: str # "1A", "7"
    text: str
    char_start: int # offsets into the normalised text
    char_end: int


# --------------------------------------------------------------------------- parsing

def html_to_txt(html):
    """Parse with Beautiful soup or lxml; Remove script, style and hidden inline
    XBRL header block; Split so that every element becomes its own line;
    Normalize spaces, 3+ blank lines etc
    """
    #1. Parse the html
    soup = BeautifulSoup(html, "lxml")
    # 2. Delete the script and style tags
    for tag in soup(["script", "style"]):
        tag.decompose()
    # 3. Delete the hidden inline XBRL header block
    for tag in soup(["ix:header"]):
        tag.decompose()
    # 4. Split the lines so every element becomes its own line
    text = soup.get_text("\n")
    # 5. Clean up spces
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    # 6. Clean up blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

def find_headings(text: str) -> list[tuple[str, int]]:
    """Every line that starts like an 'Item X' heading -> (item_id, offset)."""
    result = []
    for m in ITEM_RE.finditer(text):
        result.append((m.group(1).upper(), m.start()))
    return result


def extract_from_text(text: str, wanted=WANTED) -> dict[str, Section | None]:
    """For each wanted item, return the longest span that starts at one of its
    headings and ends at the next heading with a DIFFERENT item id."""
    headings = find_headings(text)
    out: dict[str, Section | None] = {}

    for item in wanted:
        best = None
        for i, (item_id, start) in enumerate(headings):
            if item_id != item:
                continue

            # end = the next heading that belongs to a different item
            end = len(text)
            for other_id, other_start in headings[i + 1:]:
                if other_id != item:
                    end = other_start
                    break

            # longest span wins (the table of contents loses)
            if best is None or (end - start) > (best.char_end - best.char_start):
                best = Section(item, text[start:end], start, end)

        out[item] = best   # None if the item was never found

    return out


def extract_sections(html: str, wanted=WANTED) -> dict[str, Section | None]:
    """HTML in, sections out."""
    return extract_from_text(html_to_txt(html), wanted)


# ------------------------------------------------------------------------ validation

def validate_section(section: Section, text: str) -> tuple[str, str | None]:
    """Return ("ok", None) or ("failed", reason). `text` is the full normalised document."""
    if not EXPECTED_HEADING[section.item].match(section.text):
        return "failed", "bad_start_heading"

    low, high = LENGTH_BOUNDS[section.item]
    if len(section.text) < low:
        return "failed", "too_short"
    if len(section.text) > high:
        return "failed", "too_long"

    if any(item_id != section.item for item_id, _ in find_headings(section.text)):
        return "failed", "contains_next_heading"

    # The section must stop at the start of the next item, not run off the end.
    if section.char_end >= len(text) or not ITEM_RE.match(text, section.char_end):
        return "failed", "no_end_boundary"

    return "ok", None


# ---------------------------------------------------------------------------- loading

def periods_from_rows(rows: list[dict]) -> dict[date, dict]:
    """period_end -> {fiscal_year, accession}, from financials.build_rows() output."""
    return {r["period_end"]: {"fiscal_year": r["fiscal_year"], "accession": r["accn"]}
            for r in rows}


def periods_from_db(conn, cik: str) -> dict[date, dict]:
    """The same mapping, read from the financials table."""
    cur = conn.execute(
        "SELECT DISTINCT ON (period_end) period_end, fiscal_year, accession "
        "FROM financials WHERE cik = %s ORDER BY period_end", (cik,))
    return {end: {"fiscal_year": fy, "accession": accn} for end, fy, accn in cur.fetchall()}


def match_filings(filings: list[dict], periods: dict[date, dict]) -> list[tuple[date, dict, dict]]:
    """Pair each financials period with the 10-K whose report_date is that period_end."""
    by_report_date = {}
    for f in filings:
        if f.get("report_date"):
            by_report_date[date.fromisoformat(f["report_date"])] = f

    matches = []
    for period_end in sorted(periods):
        filing = by_report_date.get(period_end)
        if filing is None:
            log.warning("no 10-K found for period ending %s", period_end)
            continue
        matches.append((period_end, periods[period_end], filing))
    return matches


def build_section_rows(base: dict, text: str, sections: dict[str, Section | None]) -> list[dict]:
    """One row per wanted item, including failed ones: the failure rate is a result."""
    rows = []
    for item in WANTED:
        sec = sections.get(item)
        if sec is None:
            rows.append({**base, "item": item, "text": None, "char_count": 0,
                         "char_start": None, "char_end": None,
                         "status": "failed", "fail_reason": "not_found"})
            continue
        status, reason = validate_section(sec, text)
        rows.append({**base, "item": item, "text": sec.text, "char_count": len(sec.text),
                     "char_start": sec.char_start, "char_end": sec.char_end,
                     "status": status, "fail_reason": reason})
    return rows


def process_filing(cik: str, ticker: str, period_end: date, period: dict,
                   filing: dict, html: bytes) -> list[dict]:
    """Parse one cached 10-K into section rows."""
    if filing["accession"] != period["accession"]:
        log.warning("%s %s: filing accession %s != financials accession %s "
                    "(reload financials?)", ticker, period_end,
                    filing["accession"], period["accession"])
    base = {
        "cik": cik,
        "ticker": ticker,
        "fiscal_year": period["fiscal_year"],
        "period_end": period_end,
        "accession": filing["accession"],
        "filed_date": date.fromisoformat(filing["filing_date"]),
        "source_url": filing["primary_document_url"],
    }
    text = html_to_txt(html)
    return build_section_rows(base, text, extract_from_text(text))


def collect_section_rows(cik: str, ticker: str, periods: dict[date, dict]) -> list[dict]:
    """Fetch (or read from cache) and parse every matching 10-K for one company."""
    rows = []
    for period_end, period, filing in match_filings(list_filings(cik), periods):
        html = fetch_filing_html(filing)
        rows += process_filing(cik, ticker, period_end, period, filing, html)
    return rows


def create_schema(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(SCHEMA_SQL)


def upsert(conn, rows: list[dict]) -> int:
    """Write rows with ON CONFLICT handling. Caller owns the transaction."""
    if not rows:
        return 0
    with conn.cursor() as cur:
        cur.executemany(UPSERT_SQL, rows)
    return len(rows)


def load_sections(cik: int | str, ticker: str, conn) -> dict:
    """Parse and store Item 1A / Item 7 for every 10-K that has a financials row."""
    cik_padded = str(cik).zfill(10)
    with conn.transaction():  # commits the read right away, so each company's write commits on its own
        periods = periods_from_db(conn, cik_padded)
    if not periods:
        raise ValueError(f"no financials rows for {ticker}; load financials first")

    rows = collect_section_rows(cik_padded, ticker, periods)
    with conn.transaction():  # all-or-nothing per company
        upsert(conn, rows)

    summary = {
        "ticker": ticker,
        "rows": len(rows),
        "ok": sum(r["status"] == "ok" for r in rows),
        "failed": [(r["fiscal_year"], r["item"], r["fail_reason"])
                   for r in rows if r["status"] != "ok"],
    }
    log.info("loaded sections %s", summary)
    return summary


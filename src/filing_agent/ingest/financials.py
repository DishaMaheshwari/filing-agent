"""Block 2: pull XBRL companyfacts and load normalized financials into Postgres."""

import json
import logging
from datetime import date

from filing_agent.ingest.edgar import get
from filing_agent.config import (
    COMPANY_FACTS_URL,
    COMPANY_FACTS_CACHE,
    CONCEPT_MAP,
    FISCAL_YEARS,
)

log = logging.getLogger(__name__)

# A fiscal year is 52/53 weeks or a calendar year: 364-371 days. The loose bounds
# only need to separate full years from the quarterly (~90 day) facts that 10-Ks
# also carry.
ANNUAL_MIN_DAYS, ANNUAL_MAX_DAYS = 340, 390

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS financials (
    cik          text    NOT NULL,
    ticker       text    NOT NULL,
    metric       text    NOT NULL,   -- normalized name: revenue, operating_income, ...
    concept      text    NOT NULL,   -- XBRL tag the value actually came from
    fiscal_year  integer NOT NULL,   -- the company's own fy label, not the calendar year
    period_start date    NOT NULL,
    period_end   date    NOT NULL,
    value_usd    numeric NOT NULL,
    accession    text    NOT NULL,   -- the ORIGINAL 10-K for this fiscal year: the join key to filing_sections
    filed_date   date    NOT NULL,   -- filing date of that original 10-K
    value_accession  text,           -- the latest 10-K that reported this period: where value_usd comes from
    value_filed_date date,
    PRIMARY KEY (cik, metric, period_end)
);
-- tables created before these two columns existed
ALTER TABLE financials ADD COLUMN IF NOT EXISTS value_accession text;
ALTER TABLE financials ADD COLUMN IF NOT EXISTS value_filed_date date;
"""

UPSERT_SQL = """
INSERT INTO financials (
    cik, ticker, metric, concept, fiscal_year,
    period_start, period_end, value_usd, accession, filed_date,
    value_accession, value_filed_date)
VALUES (
    %(cik)s, %(ticker)s, %(metric)s, %(concept)s, %(fiscal_year)s,
    %(period_start)s, %(period_end)s, %(val)s, %(accn)s, %(filed)s,
    %(value_accn)s, %(value_filed)s)
ON CONFLICT (cik, metric, period_end)
DO UPDATE SET
    ticker           = EXCLUDED.ticker,
    concept          = EXCLUDED.concept,
    fiscal_year      = EXCLUDED.fiscal_year,
    period_start     = EXCLUDED.period_start,
    value_usd        = EXCLUDED.value_usd,
    accession        = EXCLUDED.accession,
    filed_date       = EXCLUDED.filed_date,
    value_accession  = EXCLUDED.value_accession,
    value_filed_date = EXCLUDED.value_filed_date
WHERE financials.value_filed_date IS NULL
   OR EXCLUDED.value_filed_date >= financials.value_filed_date
"""


def create_schema(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(SCHEMA_SQL)


def fetch_company_facts(cik: int | str) -> dict:
    """Download the XBRL companyfacts JSON for a CIK, using the disk cache when present."""

    cik_padded = str(cik).zfill(10)
    cache_path = COMPANY_FACTS_CACHE / f"CIK{cik_padded}.json"

    if cache_path.exists():
        log.info("cache hit: %s", cache_path)
        body = cache_path.read_bytes()
    else:
        url = COMPANY_FACTS_URL.format(cik=cik_padded)
        log.info("downloading %s", url)
        body = get(url)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(body)

    return json.loads(body)


def flatten_facts(payload: dict, concept: str) -> list[dict]:
    """One flat row per annual-duration 10-K fact for a single concept (USD only)."""
    block = payload.get("facts", {}).get("us-gaap", {}).get(concept)
    if block is None:
        return []

    rows = []
    for e in block["units"].get("USD", []):
        if e.get("form") != "10-K" or e.get("fp") != "FY":
            continue
        if "start" not in e:  # instant fact (balance sheet item), not a duration
            continue
        start, end = date.fromisoformat(e["start"]), date.fromisoformat(e["end"])
        # fp == "FY" is not enough: a 10-K also tags quarterly durations.
        if not ANNUAL_MIN_DAYS <= (end - start).days <= ANNUAL_MAX_DAYS:
            continue
        rows.append({
            "concept": concept,
            "period_start": start,
            "period_end": end,
            "val": e["val"],
            "fy": e.get("fy"),
            "filed": date.fromisoformat(e["filed"]),
            "accn": e["accn"],
        })
    return rows


def dedupe(rows: list[dict]) -> list[dict]:
    """One row per period_end.

    The value comes from the most recently filed 10-K, so restatements win
    (`value_accn` / `value_filed` record which filing that was).

    The fiscal-year label, `accn` and `filed` come from the earliest 10-K that
    reported the period, i.e. the original filing for that fiscal year. In
    companyfacts `fy` is the *filing's* fiscal year, so a FY2023 figure repeated
    in the FY2025 10-K carries fy=2025. `accn` is the join key to filing_sections.
    """
    latest: dict[date, dict] = {}
    earliest: dict[date, dict] = {}
    for row in rows:
        key = row["period_end"]
        cur = latest.get(key)
        if cur is None or row["filed"] > cur["filed"]:
            if cur is not None and cur["val"] != row["val"]:
                log.info("restated %s %s: %s -> %s (accn %s)",
                         row["concept"], key, cur["val"], row["val"], row["accn"])
            latest[key] = row
        first = earliest.get(key)
        if first is None or row["filed"] < first["filed"]:
            earliest[key] = row

    return [
        {
            **latest[k],
            "fiscal_year": earliest[k]["fy"],
            "accn": earliest[k]["accn"],
            "filed": earliest[k]["filed"],
            "value_accn": latest[k]["accn"],
            "value_filed": latest[k]["filed"],
        }
        for k in latest
    ]


def extract_metric(payload: dict, candidates: list[str]) -> list[dict]:
    """Annual rows for one metric, trying candidate tags in priority order.

    Resolved per period, not per company: a filer can switch tags part-way through
    its history (MSFT's `Revenues` stops in 2010), so for each period_end the
    first candidate that has a value wins.
    """
    by_period: dict[date, dict] = {}
    for concept in candidates:
        for row in dedupe(flatten_facts(payload, concept)):
            by_period.setdefault(row["period_end"], row)
    return sorted(by_period.values(), key=lambda r: r["period_end"])


def build_rows(payload: dict, fiscal_years: list[int] | None = None) -> list[dict]:
    """All metric rows for one company, limited to the given fiscal years."""
    years = set(fiscal_years or FISCAL_YEARS)
    out = []
    for metric, candidates in CONCEPT_MAP.items():
        rows = [r for r in extract_metric(payload, candidates) if r["fiscal_year"] in years]
        if len(rows) != len(years):
            log.warning("%s: expected %d fiscal years, found %d",
                        metric, len(years), len(rows))
        out += [{**r, "metric": metric} for r in rows]
    return out


def upsert(conn, cik: str, ticker: str, rows: list[dict]) -> int:
    """Write rows with ON CONFLICT handling. Caller owns the transaction."""
    if not rows:
        return 0
    params = [{**r, "cik": cik, "ticker": ticker} for r in rows]
    with conn.cursor() as cur:
        cur.executemany(UPSERT_SQL, params)
    return len(params)


def load_financials(cik: int | str, ticker: str, conn, fiscal_years: list[int] | None = None) -> dict:
    """Fetch, normalize and upsert the selected metrics for one company.

    Returns a summary: the rows written and which XBRL tags they came from.
    """
    cik_padded = str(cik).zfill(10)
    rows = build_rows(fetch_company_facts(cik_padded), fiscal_years)

    with conn.transaction():  # all-or-nothing per company
        written = upsert(conn, cik_padded, ticker, rows)

    concepts: dict[str, set[str]] = {}
    for r in rows:
        concepts.setdefault(r["metric"], set()).add(r["concept"])
    summary = {"ticker": ticker, "rows": written,
               "concepts": {m: sorted(c) for m, c in concepts.items()}}
    log.info("loaded %s", summary)
    return summary

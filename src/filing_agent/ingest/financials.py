"""Block 2: pull XBRL companyfacts and load normalized financials into Postgres."""

import json
import logging
from collections import Counter
from datetime import date

from filing_agent.ingest.edgar import get
from filing_agent.config import (
    COMPANY_FACTS_URL,
    COMPANY_FACTS_CACHE,
    CONCEPT_MAP,
    FISCAL_YEARS,
    KNOWN_ABSENT,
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

DROP VIEW IF EXISTS v_metrics;
CREATE VIEW v_metrics AS
WITH pivot AS (
    SELECT ticker, fiscal_year, period_end,
           max(value_usd) FILTER (WHERE metric = 'revenue')          AS revenue,
           max(value_usd) FILTER (WHERE metric = 'cost_of_revenue')  AS cost_of_revenue,
           max(value_usd) FILTER (WHERE metric = 'operating_income') AS operating_income,
           max(value_usd) FILTER (WHERE metric = 'net_income')       AS net_income
    FROM financials
    GROUP BY cik, ticker, fiscal_year, period_end
)
SELECT ticker, fiscal_year, period_end,
       revenue,
       cost_of_revenue,
       revenue - cost_of_revenue                                  AS gross_profit,
       operating_income,
       net_income,
       round((revenue - cost_of_revenue) / NULLIF(revenue, 0), 4) AS gross_margin,
       round(operating_income            / NULLIF(revenue, 0), 4) AS operating_margin,
       round(net_income                  / NULLIF(revenue, 0), 4) AS net_margin
FROM pivot;

COMMENT ON VIEW v_metrics IS 'One row per company and fiscal year, built from the financials table. fiscal_year is the company''s own fiscal-year label; period_end is the calendar date that year ended (they differ for companies such as Target, whose fiscal 2023 ended in February 2024). NULL means the company did not report the metric under a comparable XBRL tag. It never means zero. Amounts are US dollars. Margins are fractions rounded to 4 decimal places (0.4464 means 44.64 percent).';
COMMENT ON COLUMN v_metrics.ticker IS 'Stock ticker symbol.';
COMMENT ON COLUMN v_metrics.fiscal_year IS 'The company''s own fiscal-year label (for example NVDA FY2024 ended in January 2024). Not the calendar year.';
COMMENT ON COLUMN v_metrics.period_end IS 'Last day of the fiscal year, as a calendar date.';
COMMENT ON COLUMN v_metrics.revenue IS 'Total revenue for the fiscal year in USD. Taken from the first available tag of several revenue tags in the company filings.';
COMMENT ON COLUMN v_metrics.cost_of_revenue IS 'Cost of revenue (cost of goods and services sold) in USD. NULL when the company does not report it under a comparable tag.';
COMMENT ON COLUMN v_metrics.gross_profit IS 'revenue - cost_of_revenue, in USD. NULL when either is NULL.';
COMMENT ON COLUMN v_metrics.operating_income IS 'Operating income (loss) in USD. NULL when the company does not report OperatingIncomeLoss.';
COMMENT ON COLUMN v_metrics.net_income IS 'Net income (loss) attributable to the company, in USD. Taken from NetIncomeLoss, or from the available-to-common-stockholders tag where that is the only one reported.';
COMMENT ON COLUMN v_metrics.gross_margin IS '(revenue - cost_of_revenue) / revenue, a fraction rounded to 4 decimal places (0.6976 means 69.76 percent). NULL when gross_profit or revenue is NULL.';
COMMENT ON COLUMN v_metrics.operating_margin IS 'operating_income / revenue, a fraction rounded to 4 decimal places (0.4464 means 44.64 percent). NULL when operating_income or revenue is NULL.';
COMMENT ON COLUMN v_metrics.net_margin IS 'net_income / revenue, a fraction rounded to 4 decimal places (0.3596 means 35.96 percent). NULL when net_income or revenue is NULL.';


-- DROP VIEW above removes every grant on the view, so the read-only role gets its access back
-- here. The role itself is created by scripts/setup_readonly_role.py; until then this does nothing.
DO $$
BEGIN
    IF EXISTS (SELECT FROM pg_roles WHERE rolname = 'filing_ro') THEN
        GRANT SELECT ON v_metrics TO filing_ro;
    END IF;
END $$;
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
    """One row per period_end, with the value from the most recently filed 10-K, so
    restatements win (`value_accn` / `value_filed` record which filing that was).

    The fiscal-year label and the original filing are NOT decided here: see period_filings()."""
    latest: dict[date, dict] = {}
    for row in rows:
        key = row["period_end"]
        cur = latest.get(key)
        if cur is None or row["filed"] > cur["filed"]:
            if cur is not None and cur["val"] != row["val"]:
                log.info("restated %s %s: %s -> %s (accn %s)",
                         row["concept"], key, cur["val"], row["val"], row["accn"])
            latest[key] = row
    return [{**row, "value_accn": row["accn"], "value_filed": row["filed"]} for row in latest.values()]


def current_period(ends: Counter) -> str:
    """The fiscal period a 10-K is *about*: the latest period end among those that carry at
    least half as many facts as the most common one. The current year always has the most
    facts or nearly as many as last year's comparison, and never fewer than half; the plain
    most-common end picked last year's in 17 of 413 filings."""
    top = ends.most_common(1)[0][1]
    return max(end for end, n in ends.items() if n >= top / 2)


def period_filings(payload: dict) -> dict[date, dict]:
    """period_end -> the 10-K whose OWN fiscal period ends then: {"fiscal_year", "accn", "filed"}.

    This is the only reliable source of the fiscal-year label and of the original filing
    (the join key to filing_sections). Going by "the earliest filing that reported a value
    under this tag" is wrong when a company changes tags: ORCL's FY2021 and FY2022 revenue
    first appear under the new tag in the FY2023 10-K, so they were labelled FY2023.
    `fy` is a property of the filing, so the filing's own `fy` is the label for its period.
    """
    per_accn: dict[str, dict] = {}
    for block in payload.get("facts", {}).get("us-gaap", {}).values():
        for entries in block["units"].values():
            for e in entries:
                if e.get("form") != "10-K" or e.get("fp") != "FY":
                    continue
                a = per_accn.setdefault(e["accn"], {"ends": Counter(), "fys": Counter(), "filed": e["filed"]})
                a["ends"][e["end"]] += 1
                a["fys"][e.get("fy")] += 1

    out: dict[date, dict] = {}
    for accn, a in per_accn.items():
        end = date.fromisoformat(current_period(a["ends"]))
        filed = date.fromisoformat(a["filed"])
        if end not in out or filed < out[end]["filed"]:     # a 10-K/A must not replace the original
            out[end] = {"fiscal_year": a["fys"].most_common(1)[0][0], "accn": accn, "filed": filed}
    return out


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


def build_rows(payload: dict, fiscal_years: list[int] | None = None, ticker: str | None = None) -> list[dict]:
    """All metric rows for one company, limited to the given fiscal years.

    A row exists only for a period that is the current period of some 10-K, and it carries
    that 10-K's fiscal-year label and accession."""
    years = set(fiscal_years or FISCAL_YEARS)
    own = period_filings(payload)
    out = []
    for metric, candidates in CONCEPT_MAP.items():
        rows = [
            {**r, "fiscal_year": own[r["period_end"]]["fiscal_year"],
             "accn": own[r["period_end"]]["accn"], "filed": own[r["period_end"]]["filed"]}
            for r in extract_metric(payload, candidates)
            if r["period_end"] in own and own[r["period_end"]]["fiscal_year"] in years
        ]
        if len(rows) != len(years):
            reason = KNOWN_ABSENT.get((ticker, metric))
            if reason:
                log.info("%s %s: %d of %d fiscal years (expected: %s)", ticker, metric, len(rows), len(years), reason)
            else:
                log.warning("%s %s: expected %d fiscal years, found %d: a tag may be missing from CONCEPT_MAP",
                            ticker or "?", metric, len(years), len(rows))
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
    rows = build_rows(fetch_company_facts(cik_padded), fiscal_years, ticker)

    with conn.transaction():  # all-or-nothing per company
        if rows:   # replace, don't merge: a corrected label must not leave the old rows behind
            conn.execute("DELETE FROM financials WHERE cik = %s", (cik_padded,))
        written = upsert(conn, cik_padded, ticker, rows)

    concepts: dict[str, set[str]] = {}
    for r in rows:
        concepts.setdefault(r["metric"], set()).add(r["concept"])
    summary = {"ticker": ticker, "rows": written,
               "concepts": {m: sorted(c) for m, c in concepts.items()}}
    log.info("loaded %s", summary)
    return summary

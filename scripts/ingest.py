"""CLI entry point: ingest XBRL financials and 10-K sections for the configured companies.

Usage:
    python scripts/ingest.py --ticker MSFT --dry-run                   # print, touch no database
    python scripts/ingest.py --ticker MSFT --only sections --dry-run   # sections only
    python scripts/ingest.py --ticker MSFT                             # load one company
    python scripts/ingest.py                                           # load every configured company
    python scripts/ingest.py --only financials                         # Block 2 only
    python scripts/ingest.py --only sections                           # Block 3 only (needs financials loaded)
"""

import argparse
import logging
import sys

import psycopg

from filing_agent import config
from filing_agent.ingest import financials, sections
from filing_agent.ingest.edgar import resolve_cik


def print_rows(ticker: str, rows: list[dict]) -> None:
    print(f"{'metric':<18} {'fy':>4} {'period_start':<12} {'period_end':<12} "
          f"{'value_usd':>20}  concept / accession")
    for r in sorted(rows, key=lambda r: (r["metric"], r["period_end"])):
        print(f"{r['metric']:<18} {r['fiscal_year']:>4} {r['period_start']!s:<12} "
              f"{r['period_end']!s:<12} {r['val']:>20,}  {r['concept']} / {r['accn']}")


def one_line(text: str) -> str:
    return " | ".join(line for line in text.splitlines() if line.strip())


def print_sections(rows: list[dict]) -> None:
    """Summary line per section, plus the first and last 300 characters to hand-read."""
    for r in sorted(rows, key=lambda r: (r["period_end"], r["item"])):
        print(f"\n{r['ticker']} FY{r['fiscal_year']} item {r['item']:<2} "
              f"{r['status'].upper()}{' (' + r['fail_reason'] + ')' if r['fail_reason'] else ''}"
              f"  chars={r['char_count']:,}  span=[{r['char_start']}:{r['char_end']}]  {r['accession']}")
        if r["text"]:
            print(f"  START: {one_line(r['text'][:300])}")
            print(f"  END:   {one_line(r['text'][-300:])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest SEC XBRL financials and 10-K sections.")
    parser.add_argument("--ticker", help="Ingest a single ticker instead of all configured companies.")
    parser.add_argument("--only", choices=["financials", "sections"],
                        help="Run one block only (default: financials, then sections).")
    parser.add_argument("--dry-run", action="store_true", help="Print the rows instead of loading them.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    tickers = [args.ticker.upper()] if args.ticker else config.COMPANIES
    do_financials = args.only in (None, "financials")
    do_sections = args.only in (None, "sections")

    try:
        if args.dry_run:
            for ticker in tickers:
                cik = resolve_cik(ticker)
                print(f"\n{ticker} (CIK {cik})")
                fin_rows = financials.build_rows(financials.fetch_company_facts(cik))
                if do_financials:
                    print_rows(ticker, fin_rows)
                if do_sections:
                    periods = sections.periods_from_rows(fin_rows)
                    print_sections(sections.collect_section_rows(cik, ticker, periods))
            return

        with psycopg.connect(config.DATABASE_URL) as conn:
            financials.create_schema(conn)
            sections.create_schema(conn)
            conn.commit()
            for ticker in tickers:
                cik = resolve_cik(ticker)
                if do_financials:
                    financials.load_financials(cik, ticker, conn)
                if do_sections:
                    sections.load_sections(cik, ticker, conn)
    except ValueError as e:
        # Includes SEC refusals (403). Stop at once: retrying a flagged IP prolongs the block.
        # Already-downloaded filings are cached, so a re-run resumes where this stopped.
        sys.exit(f"Stopped on {ticker}: {e}")


if __name__ == "__main__":
    main()

"""CLI entry point: ingest XBRL financials, 10-K sections and chunks for the configured companies.

Usage:
    python scripts/ingest.py --ticker MSFT --dry-run                   # print, touch no database
    python scripts/ingest.py --ticker MSFT --only sections --dry-run   # sections only
    python scripts/ingest.py --ticker MSFT                             # load one company
    python scripts/ingest.py                                           # load every configured company
    python scripts/ingest.py --only financials                         # Block 2 only
    python scripts/ingest.py --only sections                           # Block 3 only (needs financials loaded)
    python scripts/ingest.py --only chunks                             # Block 4 only (needs sections loaded)
    python scripts/ingest.py --only chunks --dry-run                   # chunk report; reads the DB, writes nothing
    python scripts/ingest.py --only embeddings                         # Block 5 only (needs chunks loaded)
    python scripts/ingest.py --only embeddings --dry-run               # how many chunks need a vector; no model load
"""

import argparse
import logging
import sys
from collections import Counter

import psycopg

from filing_agent import config
from filing_agent.ingest import chunking, chunks, embeddings, financials, sections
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


def print_chunk_report(rows: list[dict]) -> None:
    """The Block 4 checkpoint: chunks per company and item, and a token-length histogram."""
    if not rows:
        print("no chunks (no valid sections found for these tickers)")
        return
    per = chunks.chunks_per_section(rows)
    print(f"\n{'ticker':<7} {'FY':>4}  {'item':<4} {'chunks':>6}")
    for (ticker, fy, item), n in sorted(per.items()):
        print(f"{ticker:<7} {fy:>4}  {item:<4} {n:>6}")

    sizes = [r["embed_tokens"] for r in rows]
    hist = Counter(t // 50 * 50 for t in sizes)
    print("\nembedded tokens per chunk (header and special tokens included):")
    for b in range(0, max(sizes) // 50 * 50 + 50, 50):
        print(f"  {b:>3}-{b + 49:<3} {hist[b]:>5}  {'#' * round(60 * hist[b] / max(hist.values()))}")
    over = sum(t > chunking.MAX_EMBED_TOKENS for t in sizes)
    print(f"\nchunks: {len(rows)} | sections: {len({(r['accession_no'], r['item']) for r in rows})} "
          f"| with a table: {sum(r['has_table'] for r in rows)} | min {min(sizes)} | max {max(sizes)}")
    print(f"over {chunking.MAX_EMBED_TOKENS} tokens: {over}" + ("" if over == 0 else "   <-- BUG: the tail is invisible to the embedder"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest SEC XBRL financials, 10-K sections, chunks and embeddings.")
    parser.add_argument("--ticker", help="Ingest a single ticker instead of all configured companies.")
    parser.add_argument("--only", choices=["financials", "sections", "chunks", "embeddings"],
                        help="Run one block only (default: financials, sections, chunks, then embeddings).")
    parser.add_argument("--dry-run", action="store_true", help="Print the rows instead of loading them.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    tickers = [args.ticker.upper()] if args.ticker else config.COMPANIES
    do_financials = args.only in (None, "financials")
    do_sections = args.only in (None, "sections")
    do_chunks = args.only in (None, "chunks")
    do_embeddings = args.only in (None, "embeddings")

    try:
        if args.dry_run:
            if do_financials or do_sections:
                for ticker in tickers:
                    cik = resolve_cik(ticker)
                    print(f"\n{ticker} (CIK {cik})")
                    fin_rows = financials.build_rows(financials.fetch_company_facts(cik), ticker=ticker)
                    if do_financials:
                        print_rows(ticker, fin_rows)
                    if do_sections:
                        periods = sections.periods_from_rows(fin_rows)
                        print_sections(sections.collect_section_rows(cik, ticker, periods))
            if do_chunks:   # chunking reads the sections already stored in the database
                chunk_rows = []
                with psycopg.connect(config.DATABASE_URL) as conn:
                    for ticker in tickers:
                        chunk_rows += chunks.collect_chunk_rows(conn, resolve_cik(ticker))
                print_chunk_report(chunk_rows)
            if do_embeddings:   # reads the DB only; the model is not loaded
                with psycopg.connect(config.DATABASE_URL) as conn:
                    for ticker in tickers:
                        print(f"{ticker}: {len(embeddings.find_stale(conn, ticker))} chunks need embedding")
            return

        with psycopg.connect(config.DATABASE_URL) as conn:
            financials.create_schema(conn)
            sections.create_schema(conn)
            chunks.create_schema(conn)
            conn.commit()
            for ticker in tickers:
                cik = resolve_cik(ticker)
                if do_financials:
                    financials.load_financials(cik, ticker, conn)
                if do_sections:
                    sections.load_sections(cik, ticker, conn)
                if do_chunks:
                    chunks.load_chunks(cik, ticker, conn)
                if do_embeddings:
                    r = embeddings.load_embeddings(conn, ticker)
                    print(f"{ticker}: encoded {r['encoded']}, embedded {r['embedded']}, "
                          f"missing {r['missing']}, norm {r['norm_min']}..{r['norm_max']}")
    except ValueError as e:
        # Includes SEC refusals (403). Stop at once: retrying a flagged IP prolongs the block.
        # Already-downloaded filings are cached, so a re-run resumes where this stopped.
        sys.exit(f"Stopped on {ticker}: {e}")


if __name__ == "__main__":
    main()

"""EDGAR HTTP client: rate-limited requests, ticker -> CIK resolution, filing index."""
import re
import time
import requests
import json
import pathlib

from filing_agent.config import (
    SEC_HEADERS, COMPANY_TICKERS_URL, DATA_DIR, TICKERS_CACHE, SUBMISSION_URL,
    ARCHIVES_BASE, FILINGS_CACHE,
)

_last_request_time = 0.0

def get(url: str) -> bytes:
    """Rate-limited GET against SEC with the configured headers."""
    
    global _last_request_time

    for attempt in range(1,4):
        diff = time.monotonic() - _last_request_time
        if diff < 0.2:
            time.sleep(0.2 - diff)
        _last_request_time = time.monotonic()
        try:
            response = requests.get(url, headers=SEC_HEADERS, timeout=30)
        except requests.RequestException:
            time.sleep(2 * attempt)
            continue
        if response.status_code == 200:
            return response.content
        elif response.status_code == 403:
            # SEC uses 403 both for a bad User-Agent and for a rate-limit block.
            # Don't retry: hammering a blocked IP extends the block.
            if "Rate Threshold" in response.text:
                raise ValueError(
                    "SEC has temporarily rate-limited this IP (403 'Request Rate "
                    "Threshold Exceeded'). Wait a while before retrying."
                )
            # Show SEC's own headline (e.g. "Undeclared Automated Tool"), not the whole page.
            m = re.search(r"<title>(.*?)</title>", response.text, re.S | re.I)
            reason = " ".join(m.group(1).split()) if m else "no reason given"
            raise ValueError(
                f"SEC refused the request (403): {reason}. Check SEC_USER_AGENT in .env, "
                f"or wait if this IP was flagged. URL: {url}"
            )
        elif response.status_code == 429 or 500<=response.status_code<600:
            time.sleep(2*attempt)
        else:
            raise ValueError(f"Error: {response.status_code}")
    raise ValueError("Failed after 3 attempts")



def resolve_cik(ticker: str) -> str:
    """Resolve a ticker to a zero-padded 10-digit CIK."""
    
    if pathlib.Path(TICKERS_CACHE).exists():
        body = pathlib.Path(TICKERS_CACHE).read_bytes()
    else:
        body = get(COMPANY_TICKERS_URL)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        TICKERS_CACHE.write_bytes(body)

    # ticker.txt: one "<lowercase ticker>\t<unpadded CIK>" pair per line.
    wanted = ticker.strip().lower()
    for line in body.decode("utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == wanted:
            return parts[1].zfill(10)
    raise ValueError(f"Not present: {ticker}")

    


def list_filings(cik: str, form: str = "10-K") -> list[dict]:
    """Return the filing index (accession number, filing date, primary document URL)."""
    URL = SUBMISSION_URL.format(cik=cik)
    body = get(URL)
    data = json.loads(body)
    recent = data["filings"]["recent"]

    # Turn parallel lists into one dict per filing
    rows = [dict(zip(recent.keys(), values)) for values in zip(*recent.values())]

    filings = []
    for row in rows:
        if row['form']!= form:
            continue
        accession = row['accessionNumber']
        accession_nodash =  accession.replace("-", "")
        doc_url = f"{ARCHIVES_BASE}/{int(cik)}/{accession_nodash}/{row['primaryDocument']}"
        filings.append({
            "accession": accession,
            "filing_date": row['filingDate'],
            "report_date": row['reportDate'],
            "primary_document_url": doc_url
        })
    return filings


def fetch_filing_html(filing: dict) -> bytes:
    """Return the 10-K's primary document, downloading it only if not cached.

    `filing` is one entry from list_filings(). The cache file is named by
    accession number, which is unique per filing.
    """
    cache_path = FILINGS_CACHE / f"{filing['accession']}.htm"
    if cache_path.exists():
        return cache_path.read_bytes()

    body = get(filing["primary_document_url"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(body)
    return body

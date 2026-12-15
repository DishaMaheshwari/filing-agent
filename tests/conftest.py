"""Shared fixtures.

filing_agent.config raises at import time when SEC_USER_AGENT is unset, and
sections.py imports edgar.py which imports config. Set a dummy value first so the
parsing tests run on a machine (or CI) with no .env. No test here touches the network.
"""
import os
import pathlib

os.environ.setdefault("SEC_USER_AGENT", "pytest pytest@example.com")

import pytest  # noqa: E402

from filing_agent.ingest import sections  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

# The real 10-K cached by fetch_filing_html (data/ is gitignored, so it may be absent).
MSFT_ACCESSION = "0001193125-26-323660"
MSFT_HTML_PATH = REPO_ROOT / "data" / "raw" / "filings" / f"{MSFT_ACCESSION}.htm"


@pytest.fixture(scope="session")
def msft_html() -> bytes:
    if not MSFT_HTML_PATH.exists():
        pytest.skip(f"cached filing not found: {MSFT_HTML_PATH}")
    return MSFT_HTML_PATH.read_bytes()


@pytest.fixture(scope="session")
def msft_text(msft_html) -> str:
    # Parsing an ~8 MB document takes seconds, so do it once per test run.
    return sections.html_to_txt(msft_html)


@pytest.fixture(scope="session")
def msft_sections(msft_text) -> dict:
    return sections.extract_from_text(msft_text)

"""Central configuration: target companies, SEC request headers, database URL."""

import os
from dotenv import load_dotenv 
import pathlib

# Read .env into the environment before anything below reads os.environ.
load_dotenv()

# Tickers in scope (target: 25 companies x 2 fiscal years). Placeholder
# examples -- replace with the final evaluation universe.
COMPANIES: list[str] = [
    "MSFT", "CRM", "ADBE", "ORCL", "NOW",
    "NVDA", "INTC", "AMD", "QCOM", "MU",
    "WMT", "TGT", "COST", "NKE", "SBUX",
    "PFE", "MRK", "CVS", "UNH", "MRNA",
    "CAT", "BA", "XOM", "CVX", "DE",
]

FISCAL_YEARS: list[int] = [2023, 2024]

# SEC requires a descriptive User-Agent with contact info on every request.
# Set SEC_USER_AGENT="Your Name your@email.com" in .env.
SEC_USER_AGENT: str = os.environ.get("SEC_USER_AGENT", "").strip()
if not SEC_USER_AGENT:
    raise RuntimeError(
        'SEC_USER_AGENT is not set. Add SEC_USER_AGENT="Your Name your@email.com" to .env'
    )


SEC_HEADERS: dict[str, str] = {
    "User-Agent": SEC_USER_AGENT,
    "Accept-Encoding": "gzip, deflate",
}

COMPANY_TICKERS_URL: str = "https://www.sec.gov/include/ticker.txt"
# Anchored to the repo root so the cache location doesn't depend on the cwd.
DATA_DIR = pathlib.Path(__file__).resolve().parents[2] / "data"
TICKERS_CACHE = DATA_DIR / "ticker.txt"
SUBMISSION_URL: str = "https://data.sec.gov/submissions/CIK{cik}.json"
ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"
COMPANY_FACTS_URL: str = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
COMPANY_FACTS_CACHE =  DATA_DIR / "raw" / "companyfacts"
FILINGS_CACHE = DATA_DIR / "raw" / "filings"

# SEC fair-access limit is 10 requests/second; stay under it.
SEC_MAX_REQUESTS_PER_SECOND: int = 5

SEC_BASE_URL: str = "https://www.sec.gov"
SEC_DATA_URL: str = "https://data.sec.gov"

DATABASE_URL: str = os.environ.get(
    "DATABASE_URL",
    "postgresql://filing:filing@localhost:5433/filing_agent",
)

CONCEPT_MAP = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss"],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold"]
}
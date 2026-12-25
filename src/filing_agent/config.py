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

# Everyday names, so the SQL prompt can tell the model that "Walmart" means WMT. Checked against
# the EDGAR entity names in the cached company facts on 2026-12-24. A test keeps the keys in step
# with COMPANIES.
COMPANY_NAMES: dict[str, str] = {
    "MSFT": "Microsoft", "CRM": "Salesforce", "ADBE": "Adobe", "ORCL": "Oracle", "NOW": "ServiceNow",
    "NVDA": "Nvidia", "INTC": "Intel", "AMD": "Advanced Micro Devices", "QCOM": "Qualcomm", "MU": "Micron Technology",
    "WMT": "Walmart", "TGT": "Target", "COST": "Costco", "NKE": "Nike", "SBUX": "Starbucks",
    "PFE": "Pfizer", "MRK": "Merck", "CVS": "CVS Health", "UNH": "UnitedHealth Group", "MRNA": "Moderna",
    "CAT": "Caterpillar", "BA": "Boeing", "XOM": "Exxon Mobil", "CVX": "Chevron", "DE": "Deere",
}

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

# Model-written SQL runs as this role: SELECT on v_metrics and nothing else. It is created by
# scripts/setup_readonly_role.py. Never point this at the superuser in DATABASE_URL.
READONLY_ROLE: str = "filing_ro"
READONLY_DATABASE_URL: str = os.environ.get(
    "READONLY_DATABASE_URL",
    f"postgresql://{READONLY_ROLE}:{READONLY_ROLE}@localhost:5433/filing_agent",
)

CONCEPT_MAP = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    "operating_income": ["OperatingIncomeLoss"],
    # CAT reports "Profit" under these two instead of NetIncomeLoss: attributable to common
    # stockholders first (the same meaning NetIncomeLoss has), ProfitLoss (includes the tiny
    # non-controlling interest) only as the last resort.
    "net_income": ["NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"],
    # Do NOT add CostsAndExpenses here: it is total costs INCLUDING operating expenses, so it
    # would make a gross margin of ~15% for a company whose real one is far higher.
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold"],
}

# (ticker, metric) pairs for which SEC's company-facts data has no matching standard tag. Checked
# against every candidate tag, not assumed. These gaps are expected, so they log at INFO; any
# other missing metric logs a WARNING because it probably means a tag is missing from CONCEPT_MAP.
_NO_OPERATING_INCOME = "no operating-income tag in company facts; only pre-tax income is available"
_NO_COST_OF_REVENUE = ("no cost-of-revenue tag in company facts; the only cost tag is CostsAndExpenses, "
                       "total costs including operating expenses (the company may use a custom tag)")
KNOWN_ABSENT = {
    ("CVX", "operating_income"): _NO_OPERATING_INCOME,
    ("MRK", "operating_income"): _NO_OPERATING_INCOME,
    ("NKE", "operating_income"): _NO_OPERATING_INCOME,
    ("PFE", "operating_income"): _NO_OPERATING_INCOME,
    ("XOM", "operating_income"): _NO_OPERATING_INCOME,
    ("DE", "cost_of_revenue"): _NO_COST_OF_REVENUE,
    ("ORCL", "cost_of_revenue"): _NO_COST_OF_REVENUE,
    ("SBUX", "cost_of_revenue"): _NO_COST_OF_REVENUE,
    ("XOM", "cost_of_revenue"): _NO_COST_OF_REVENUE,
}

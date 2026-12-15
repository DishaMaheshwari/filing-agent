import csv
from filing_agent.config import FILINGS_CACHE
from filing_agent.ingest.sections import html_to_txt, extract_from_text, validate_section

CSV = r"C:\Users\user\AppData\Local\Temp\claude\s\969997935499\scratchpad\primary_document_urls.csv"
meta = {r["accession"]: r for r in csv.DictReader(open(CSV, encoding="utf-8"))}

rows = []
for path in FILINGS_CACHE.glob("*.htm"):
    m = meta.get(path.stem, {})
    text = html_to_txt(path.read_bytes())
    for item, sec in extract_from_text(text).items():
        if sec is None:
            status, reason, n = "failed", "not_found", 0
        else:
            status, reason = validate_section(sec, text)
            n = len(sec.text)
        rows.append((m.get("ticker", "?"), m.get("report_date", "?"), path.stem, item, status, reason or "", n))

for r in sorted(rows):
    print(f"{r[0]:5} {r[1]}  {r[2]}  {r[3]:3} {r[4]:6} {r[5]:22} {r[6]:>9,}")

ok = sum(r[4] == "ok" for r in rows)
print(f"\n{ok}/{len(rows)} ok, {len(rows) - ok} failed")
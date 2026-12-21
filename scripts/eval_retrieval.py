"""Score dense, keyword and hybrid retrieval on the seed queries in docs/retrieval_queries.md.

    python scripts/eval_retrieval.py

A query is a hit at depth d if any acceptable chunk is in the top d results. Reported:
hit@1, hit@5, hit@30 (the depth Block 3 passes onward) and MRR (mean of 1/rank of the first
acceptable chunk, 0 when it is not in the top 30). Ten queries is a sanity check, not a benchmark.
"""
import re
from pathlib import Path

import psycopg

from filing_agent import config, search

QUERIES_MD = Path(__file__).resolve().parents[1] / "docs" / "retrieval_queries.md"
DEPTH = 30


def load_queries(path: Path = QUERIES_MD) -> list[dict]:
    """Read id, question, ticker, fiscal year and acceptable chunk ids from the markdown file."""
    text = path.read_text(encoding="utf-8")
    queries = []
    for block in re.split(r"(?m)^## (?=Q\d+ )", text)[1:]:
        qid, qtype = re.match(r"(Q\d+) · (\S+) · ", block).groups()
        ticker, fy = re.search(r"ticker = `(\w+)`, fiscal_year = `(\d+)`", block).groups()
        expected = [re.search(r"\*\*Answer chunk:\*\* `([^`]+)`", block).group(1)]
        also = re.search(r"\*\*Also correct[^\n]*", block)
        if also:
            expected += re.findall(r"`([^`]+)`", also.group(0))
        queries.append({
            "id": qid, "type": qtype, "ticker": ticker, "fy": int(fy), "expected": expected,
            "question": re.search(r"\*\*Question:\*\* (.+)", block).group(1).strip(),
        })
    return queries


def first_rank(results: list[dict], expected: list[str]) -> int | None:
    """1-based rank of the first acceptable chunk, or None if it is not in `results`."""
    for rank, r in enumerate(results, start=1):
        if r["chunk_id"] in expected:
            return rank
    return None


def summarize(ranks: list[int | None]) -> dict:
    n = len(ranks)
    return {
        "hit@1": sum(r is not None and r <= 1 for r in ranks),
        "hit@5": sum(r is not None and r <= 5 for r in ranks),
        f"hit@{DEPTH}": sum(r is not None and r <= DEPTH for r in ranks),
        "mrr": sum(1 / r for r in ranks if r) / n,
        "n": n,
    }


def check_chunks_exist(queries: list[dict]) -> None:
    """Fail loudly if re-chunking changed an id, rather than scoring a silent zero."""
    wanted = {c for q in queries for c in q["expected"]}
    with psycopg.connect(config.DATABASE_URL) as conn:
        found = {r[0] for r in conn.execute("SELECT chunk_id FROM chunks WHERE chunk_id = ANY(%s)", (list(wanted),))}
    if wanted - found:
        raise SystemExit(f"expected chunks missing from the database (re-chunked?): {sorted(wanted - found)}")


def main() -> None:
    queries = load_queries()
    check_chunks_exist(queries)
    modes = {
        "dense": search.search_dense,
        "keyword": search.search_keyword,
        "hybrid": search.search_hybrid,
    }
    ranks: dict[str, list] = {m: [] for m in modes}
    print(f"{'id':<4} {'type':<11} {'company':<10} " + " ".join(f"{m:>8}" for m in modes) + "   (rank of the first correct chunk)")
    for q in queries:
        row = []
        for mode, fn in modes.items():
            r = first_rank(fn(q["question"], DEPTH, q["ticker"], q["fy"]), q["expected"])
            ranks[mode].append(r)
            row.append("-" if r is None else str(r))
        print(f"{q['id']:<4} {q['type']:<11} {q['ticker'] + ' FY' + str(q['fy']):<10} " + " ".join(f"{x:>8}" for x in row))

    print(f"\n{'':<9}{'hit@1':>7}{'hit@5':>7}{f'hit@{DEPTH}':>8}{'MRR':>7}")
    for mode in modes:
        s = summarize(ranks[mode])
        print(f"{mode:<9}{s['hit@1']:>5}/{s['n']}{s['hit@5']:>5}/{s['n']}{s[f'hit@{DEPTH}']:>6}/{s['n']}{s['mrr']:>7.2f}")


if __name__ == "__main__":
    main()

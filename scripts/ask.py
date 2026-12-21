"""Ask one question and read the top chunks:  python scripts/ask.py "..." --ticker NVDA --fy 2024"""
import argparse
import textwrap

from filing_agent import rerank, search


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--ticker")
    p.add_argument("--fy", type=int)
    p.add_argument("--item", help="1A or 7")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--mode", choices=["dense", "keyword", "hybrid", "rerank"], default="dense",
                   help="dense = embedding similarity, keyword = Postgres full-text rank, "
                        "hybrid = both fused with reciprocal rank fusion, "
                        "rerank = hybrid, then a cross-encoder re-scores the top --depth")
    p.add_argument("--depth", type=int, default=search.RERANK_DEPTH,
                   help="rerank only: how many fused candidates the cross-encoder scores")
    p.add_argument("--reranker", choices=sorted(rerank.RERANKERS), default=rerank.DEFAULT_RERANKER,
                   help="rerank only: which cross-encoder")
    p.add_argument("--no-prefix", action="store_true",
                   help="dense only: skip the query instruction (experiment)")
    a = p.parse_args()

    timings: dict = {}
    if a.mode == "dense":
        results = search.search_dense(a.question, a.k, a.ticker, a.fy, a.item,
                                      use_prefix=not a.no_prefix, timings=timings)
        label = f"dense, prefix {'off' if a.no_prefix else 'on'}"
    elif a.mode == "keyword":
        results = search.search_keyword(a.question, a.k, a.ticker, a.fy, a.item, timings=timings)
        label = "keyword"
    elif a.mode == "hybrid":
        results = search.search_hybrid(a.question, a.k, a.ticker, a.fy, a.item, timings=timings)
        label = "hybrid: dense + keyword, RRF"
    else:
        results = search.search_reranked(a.question, a.k, a.ticker, a.fy, a.item,
                                         depth=a.depth, reranker=a.reranker, timings=timings)
        label = f"rerank: hybrid top {a.depth} re-scored by {a.reranker}"
    print(f"\nQ: {a.question}   ({label})")
    if not results:
        print("\n(no results)")
    for rank, r in enumerate(results, 1):
        if a.mode == "dense":
            score = f"sim={r['similarity']:.3f}"
        elif a.mode == "keyword":
            score = f"score={r['score']:.3f}"
        elif a.mode == "hybrid":   # "-" means that retriever did not return the chunk
            ranks = "  ".join(f"{name}#{pos or '-'}" for name, pos in r["ranks"].items())
            score = f"rrf={r['rrf_score']:.4f}  {ranks}"
        else:
            score = f"rerank={r['rerank_score']:.2f}  (was #{r['fused_rank']})"
        print(f"\n#{rank}  {score}  {r['ticker']} FY{r['fiscal_year']} Item {r['item']}  [{r['chunk_id']}]")
        print(textwrap.shorten(r["text"], 350, placeholder=" ..."))

    print("\ntimings (ms): " + "  ".join(f"{name}={ms:.0f}" for name, ms in timings.items()))


if __name__ == "__main__":
    main()

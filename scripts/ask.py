"""Ask one question and read the top chunks:  python scripts/ask.py "..." --ticker NVDA --fy 2024"""
import argparse
import textwrap

from filing_agent import search


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--ticker")
    p.add_argument("--fy", type=int)
    p.add_argument("--item", help="1A or 7")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--no-prefix", action="store_true", help="skip the query instruction (experiment)")
    a = p.parse_args()

    results = search.search(a.question, a.k, a.ticker, a.fy, a.item, use_prefix=not a.no_prefix)
    print(f"\nQ: {a.question}   (prefix: {'off' if a.no_prefix else 'on'})")
    for rank, r in enumerate(results, 1):
        print(f"\n#{rank}  sim={r['similarity']:.3f}  {r['ticker']} FY{r['fiscal_year']} "
              f"Item {r['item']}  [{r['chunk_id']}]")
        print(textwrap.shorten(r["text"], 350, placeholder=" ..."))


if __name__ == "__main__":
    main()
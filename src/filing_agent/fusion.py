"""Reciprocal rank fusion: merge several ranked lists into one. Pure functions, no database."""

RRF_K = 60  # the standard constant; larger values flatten the gap between rank 1 and rank 10

def fuse_rrf(
    ranked_lists: dict[str, list[dict]],
    k: int = RRF_K,
    top_n: int | None = None,
) -> list[dict]:
    """Fuse ranked lists of chunk dicts (best first, each with a 'chunk_id').

    A chunk's score is the sum over lists of 1 / (k + rank), with rank starting at 1.
    A chunk missing from a list adds nothing for that list. Each returned row carries
    `rrf_score` and `ranks` ({list name: rank or None}) so you can see why it landed
    where it did. Retriever-specific scores are dropped: they are on different scales.
    """
    fused: dict[str, dict] = {}
    for name, rows in ranked_lists.items():
        seen = set()
        for rank, row in enumerate(rows, start=1):
            chunk_id = row["chunk_id"]
            if chunk_id in seen:          # a list should not repeat a chunk; count it once if it does
                continue
            seen.add(chunk_id)
            if chunk_id not in fused:
                fields = {f: v for f, v in row.items() if f not in ("similarity", "score")}
                fused[chunk_id] = {**fields, "rrf_score": 0.0, "ranks": dict.fromkeys(ranked_lists)}
            fused[chunk_id]["rrf_score"] += 1.0 / (k + rank)
            fused[chunk_id]["ranks"][name] = rank

    def order(entry):
        best_rank = min(r for r in entry["ranks"].values() if r is not None)
        return (-entry["rrf_score"], best_rank, entry["chunk_id"])   # ties: better best rank, then id

    result = sorted(fused.values(), key=order)
    return result if top_n is None else result[:top_n]

### Design

#### 1. Problem

Sell-side and buy-side equity analysts cover 15–20 companies each and have to defend a rating with evidence from the filings. One of the questions that most often decides a rating change is whether a company's disclosed risks moved in step with its profitability — because the interesting cases are the mismatches: margin compressing with no corresponding change in risk language, or a new risk factor appearing before the numbers deteriorate. Answering it today means reading hundreds of pages of narrative disclosure and separately pulling financial figures out of statements, per company, and the workload is bursty: during earnings season hundreds of filings land inside a two-week window while the market is already repricing. The difficulty is not document length. It is that the question decomposes into two sub-questions whose answers live in different places — the risk language in the filing's narrative sections, the margin in the tagged XBRL financial data — and the answer only exists once those two results are aligned to the same periods and joined. That decomposition, tool selection and join is what an agent does and a single retrieval call cannot, and grounding every claim in a cited filing section is what makes the output defensible enough to put in a note.

#### 2. Users and non-goals

**Primary — sell-side equity research analyst.** Covers 15–20 companies
and must defend a rating with filing evidence. Knows the sector, the
company and the accounting. Consequence for output: lead with the delta
and its citation (period, section, filing); no explanatory padding.

**Secondary — supervisory reviewer at the same bank.** Research is
reviewed before publication to confirm every claim is substantiated.
Wants the citation trail more than the synthesis.

**Non-goals**
- No ratings, price targets or investment advice. The system surfaces
  evidence; the analyst decides. A safety choice, not a limitation.
- No forecasting. It reports what was disclosed and reported. Prediction
  is a different problem with different evaluation.
- No private companies or non-SEC filers. Out of scope by data.
- No real-time market or price data. Different source, different latency
  profile, different system.
- Scoped to 25 companies x 2 fiscal years, so the evaluation set can be
  built and verified by hand. The architecture doesn't change at 5,000
  companies; the infrastructure does.

3. Three example questions
4. Data
5. Architecture
#### 6. Design decisions and rejected alternatives

##### 6.1 Retrieval: keyword search and fusion

**Decision.** Hybrid retrieval inside one Postgres store. Dense search (`bge-base-en-v1.5`, cosine) and keyword search (`tsvector` + GIN index, `english` configuration, `ts_rank`) each return their top 30 chunks. Reciprocal rank fusion merges them and the top 30 go onward. Both retrievers apply the same ticker, fiscal-year and item filters, through one shared helper.

**Why keyword search at all.** Dense retrieval blurs exact tokens: names, accounting standards, figures. "ASC 606" occurs in 1 of 1,009 chunks and "Hyperforce EU Operating Zone" in 1. Neither retriever is enough alone. On "How does Microsoft describe commercial cloud revenue growth?" the answer chunk is rank 7 for dense and rank 2 for keyword. On "What risks does Adobe see in putting generative AI into its products?" it is rank 1 for dense and rank 8 for keyword.

**The trade-off: `ts_rank` is not BM25.** BM25 weights rare words higher (inverse document frequency), saturates repeated terms (`k1`) and normalises for length (`b`). `ts_rank` scores from the document's own term frequency, proximity and weights. It sees no corpus statistics, so it has no IDF and no `k1`/`b`; length normalisation exists only as an optional flag. We match on *any* question word, so a common word like "products" counts as much as a rare one. This is visible in the results: the Adobe question above, and the Oracle/Cerner question (rank 6; "Cerner" is in 21 chunks of that filing), are the keyword misses. Accepted for v1 because it keeps one store and one backup, and the effect is measured, not assumed (see below).

Two ranking variants were tried on the seed queries. Length normalisation (flag 32) changed no rank. `ts_rank_cd` (cover density) was clearly worse (MRR 0.37 against 0.68), so the default `ts_rank` stays.

**Query construction.** `websearch_to_tsquery` joins terms with AND. A natural-language question then matches 0 of 1,009 chunks, so the query is rewritten to OR. The cost is that ranking carries all the weight: an OR query matched 30 to 91 of the 76 to 114 chunks left after the ticker and year filter. Stemming has a side effect: "recognised" and "recognized" stem differently, and the filings use US spelling, so a British-spelt query silently loses that term. Not mitigated in v1.

**Fusion: reciprocal rank fusion.** Each chunk scores the sum of 1 / (60 + rank) over the lists it appears in. Dense similarities (about 0.7 to 0.8) and `ts_rank` scores (about 0.05 to 0.09) are on different scales, and RRF uses only ranks, so there is no normalisation and no weight to tune. A chunk absent from a list gets nothing from it, so an empty keyword result degrades to the dense order. Ties break by best rank, then chunk id, so results are deterministic. Each fused row keeps its rank in each list, so any result can be explained.

**Rejected for v1: a true BM25 extension.** Checked 2026-12-20.

| Option | Why not now |
|---|---|
| `pg_textsearch` (Tiger Data; Postgres license) | Supports Postgres 17 and later. We run 16, so it needs a major-version move and a custom image, plus `shared_preload_libraries` and a restart. It applies other `WHERE` conditions after BM25 scoring. |
| ParadeDB `pg_search` | AGPL-3.0 or commercial license; replaces the pgvector image. |
| VectorChord-BM25 | Listed as AGPL-3.0; needs a separate tokenizer extension. |

None of these is ruled out on quality. What would change the decision: scoring true BM25 against `ts_rank` on the golden set. **That comparison has not been run yet.** The two keyword misses above are the common-word cases BM25 is designed to fix, which is why it is the first thing to try.

**Result on the seed set.** Ten hand-written questions with known answers from the cached filings (`docs/retrieval_queries.md`, scored by `scripts/eval_retrieval.py`). Hit means an acceptable chunk is in the top k.

| | hit@1 | hit@5 | hit@30 | MRR |
|---|---|---|---|---|
| dense | 4/10 | 7/10 | 10/10 | 0.50 |
| keyword | 5/10 | 8/10 | 10/10 | 0.68 |
| hybrid | 3/10 | 10/10 | 10/10 | 0.54 |

Hybrid never lost the answer from the top 5, which neither retriever managed alone. It does not rank the answer first as reliably as keyword alone, because RRF averages: when one retriever has the answer at rank 1 and the other has it low, the fused rank drops. We therefore treat hybrid as a recall mechanism: it makes sure the answer is among the 30 candidates, and ordering within them is left to the next stage.

**Limits of this evidence.**
- Ten queries is a sanity check, not a benchmark.
- Half are exact-term queries, which favour keyword search, and one was chosen because dense retrieval had already failed on it.
- At depth 30 all three retrievers score 10/10. After the ticker and year filter only 76 to 114 chunks remain, so 30 candidates is a quarter to two-fifths of the pool and the test cannot separate them there.
- Only Items 1A and 7 of six companies are indexed (INTC failed section validation), and CRM has one fiscal year.

Sources: [pg_textsearch README](https://raw.githubusercontent.com/timescale/pg_textsearch/main/README.md), [pg_textsearch v1.0 announcement](https://www.postgresql.org/about/news/pg_textsearch-v10-3264), [ParadeDB](https://www.github.com/paradedb/paradedb), [VectorChord-BM25 install guide](https://www.enterprisedb.com/docs/pg_extensions/vectorchord_bm25/installing).

7. Evaluation plan
8. Success criteria
9. Limitations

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

##### 6.2 Model-written SQL: a parser in front, a read-only role behind

**Decision.** Numeric questions are answered by a query a language model writes over one view, `v_metrics`. That query is untrusted input. It passes five layers, and only the fourth is a guarantee.

| # | Layer | Stops | Can it be wrong? |
|---|---|---|---|
| 1 | Parse with sqlglot (Postgres dialect): exactly one statement, a SELECT or a UNION of SELECTs, no INSERT, UPDATE, DELETE or MERGE anywhere in the tree, no `SELECT INTO`, no `FOR UPDATE` | stacked statements, DDL, writes hidden in a CTE | Yes. A parser can read a string differently from Postgres. |
| 2 | Allowlist: every table read is `v_metrics` (names defined by a WITH in the same query are fine), no table functions, no function sqlglot does not recognise | other tables, catalogs, `pg_sleep`, `set_config`, `pg_read_file`, `generate_series` | Yes |
| 3 | LIMIT: add 200 when missing, lower anything larger, including `ALL` and `NULL` | unbounded result sets | Yes |
| 4 | Run as role `filing_ro`: `SELECT` on `v_metrics` and nothing else, inside a `READ ONLY` transaction that is always rolled back | everything layers 1 to 3 missed | No. Postgres enforces it. |
| 5 | `statement_timeout` of 5 s, plus a client-side watchdog that cancels the query 1 s later | runaway queries | The database timeout alone can be switched off by the query itself. |

**Why not `startswith("select")`.** It fails in both directions. `SELECT 1; DROP TABLE financials` and `SELECT * INTO copy FROM v_metrics` both start with SELECT and both change the database. `WITH a AS (...) SELECT ...`, a legitimate shape for growth and ranking queries, does not start with it. Structure, not text, decides: the parser gives the type of each node and what is inside it. Even that needs care. sqlglot parses `WITH x AS (DELETE FROM financials RETURNING *) SELECT * FROM x` as a SELECT at the top of the tree, so the guard walks the whole tree for data-changing nodes. It also parses `this is not sql` without error (as a NOT expression), so the statement-type check is what refuses it.

**Why the role is the guarantee.** A parser reads text and the database enforces permissions. Checked on Postgres 16.16 on 2026-12-24: a role with `SELECT` on a view can read the view but not the table underneath it, because a view runs with its owner's rights. Eleven attacks were sent to the database as that role with the guard bypassed, and all eleven were refused with "permission denied" or "read-only". They were:
- reading `financials` directly
- a data-modifying CTE
- an INSERT through a CTE
- `SELECT INTO`
- `CREATE TABLE AS`
- a temp table
- `FOR UPDATE`
- reading `pg_shadow`
- three statements that first switch read-only off and then insert, delete or drop

The one thing privileges alone would allow is a temp table, since any role may create one. Read-only mode refuses it. There are two independent read-only settings (the role's default and the executor's own `READ ONLY` transaction), and a test turns the first off to show the second still holds.

**Findings that changed the design.**
1. **The timeout can be switched off by the query.** Under the database timeout alone, `SELECT set_config('statement_timeout','0',false); SELECT pg_sleep(8)` ran its full 8 seconds, because the setting persists for the session and applies per statement. Fixes: `SET LOCAL` inside the transaction, a new connection per query so no setting leaks to the next one, a client-side watchdog that calls `cancel()` at the limit plus 1 s, and layers 1 and 2 refusing stacked statements and `set_config`.
2. **`DROP VIEW` erases the role's access.** The schema build drops and recreates `v_metrics`, which silently removed the grant on every rebuild. The grant is now re-issued at the end of the schema script (guarded, so it does nothing until the role exists), and a test rebuilds the schema in a throwaway database and checks the role can still read.
3. **Unknown functions are the tell.** `pg_sleep`, `set_config`, `pg_read_file`, `nextval`, `lo_import` and `dblink` all parse as an anonymous function. Every ordinary analytic function (`round`, `lag`, `percentile_cont`, `FILTER`, `ntile`, `first_value`, `to_char`) is typed. Rejecting the anonymous ones costs nothing on normal queries: all 11 reference queries and 23 other legitimate test queries pass.
4. **The SQL that runs is the SQL that was checked.** The guard returns text regenerated from the parsed tree, comments dropped, and that is what executes. If sqlglot and Postgres ever read one string differently, what was inspected is still what runs. The cost is cosmetic rewrites (`::numeric` becomes `CAST(... AS DECIMAL)`); every reference query returns identical rows after the rewrite.

**Choices and their cost.**

| Choice | Why | Cost |
|---|---|---|
| CTEs and UNION allowed | Growth and ranking queries need them | A wider tree to check, covered by tests |
| Unknown functions refused | Closes `pg_sleep`, `set_config`, file and network functions | A harmless function sqlglot does not model would be refused. None seen in 34 queries. |
| LIMIT clamped to 200, not refused | The model does not need to know the cap, and `truncated` tells the answer stage rows may be missing | `LIMIT 5+5` and `FETCH FIRST` are refused outright |
| One connection per query | No session state leaks between queries | A connection set-up per call. Not measured. |
| Dev password `filing_ro` for the role | Local development, same as the existing `filing:filing` | Must be overridden with `READONLY_DATABASE_URL` anywhere shared |

**How it was tested.** 117 tests need no database: 56 attack strings each pinned to one of 12 rejection codes, 23 legitimate queries (each also re-validated to check the rewrite is stable), and all 11 reference queries. 24 more run against a real Postgres, including the 11 direct attacks. Nine deliberate breakages were each caught: skipping the tree walk, accepting any table, never adding a LIMIT, allowing unknown functions, allowing stacked statements, running the original text instead of the regenerated SQL, removing the watchdog, forgetting the re-grant, and removing the executor's own `READ ONLY`. The last one was not caught at first, because the role's default setting does the same job, so a test now turns that setting off to prove the second lock holds.

**Limits.**
- The guard cannot tell whether a valid query answers the question asked. The dev set `docs/sql_questions.md` measures that.
- The role can read catalog metadata (table and column names). This is acceptable for public data. `pg_shadow` is denied.
- A valid but expensive query is bounded by the 5 s timeout, not by cost. That is harmless at 50 rows and needs rethinking at scale.
- Setting up the role is a manual step (`scripts/setup_readonly_role.py`). Until it is run, the 24 database tests skip and `generate_sql` cannot read its context.
- sqlglot is not pinned. A version change can alter how a string parses, and the 56 attack cases are the regression check. Tested on sqlglot 30.41 only.
- Not tested: concurrent load and connection pooling.

##### 6.3 Scoring model-written SQL: compare results, not text

**Decision.** A model's query is scored by running it and comparing its result with the result of a query written by hand, not by comparing SQL strings. Two correct queries can look nothing alike, and the same wrong idea can be written many ways. The expected answers do not come from the pipeline under test: they were recomputed from the raw EDGAR company-facts files with separate code, so a bug in our ingest cannot hide behind them.

**Where an expected answer comes from.**

| Link | What it is | What it catches |
|---|---|---|
| 1. Raw EDGAR JSON | Figures recomputed with a separate script (its own tag lists, its own pick of the annual 10-K fact, its own margin arithmetic) | A wrong number in `v_metrics` |
| 2. `reference_sql` | A hand-written query on `v_metrics`; a test requires it to reproduce link 1 exactly | A wrong reference query, or a view that drifted after re-ingest |
| 3. The model's query | Run through the guard and the read-only role; its result is compared with link 2 | A model that misreads the question, the schema or the NULLs |

Checked on 2026-12-25: the separate recomputation matched all 300 numbers in `v_metrics` (50 rows, 6 numeric columns). It first showed four differences, all the check script's fault: it looked for `NetIncomeLoss` only, and Caterpillar reports net income under `NetIncomeLossAvailableToCommonStockholdersBasic`, the fallback the view already documents. With that tag added there were none.

**Why not compare SQL text.** The first live run showed it. For "highest gross margin among seven companies", two of which report no gross margin, `gpt-oss-20b` wrote `ORDER BY gross_margin DESC NULLS LAST` while the other two models wrote `AND gross_margin IS NOT NULL`. For a two-year comparison `gpt-oss-120b` returned one row with two columns where the others returned two rows. All were correct, and a string or pattern check would have failed some of them.

**What the comparison allows and refuses** (`execution_match`):

| Allowed | Refused |
|---|---|
| Extra columns (the prompt asks for `ticker` and `fiscal_year` beside a figure) | More rows than the hand-written query returns: a dump, or both years when one was asked for |
| The same values in another shape: two rows, or one row with two columns | A missing value, or an empty result |
| Tickers in any case; ratios within 0.0001 | Dollars off by 1; a percentage where a fraction is stored (12.42 against 0.1242) |
| Any row order, unless the question is a ranking | A ranking in the wrong order; NULL standing in for 0, or 0 for NULL |

**The smoke set.** Ten questions on companies the dev set and the prompt's examples do not use (the two rankings range over all 25): three plain lookups, two comparisons across two years, a ranking among seven named companies with two NULL gross margins, a ranking of the three lowest across all companies, and three that must be refused (a figure that is not a column, a question that needs the filing text, a company not in the corpus). It is a smoke test, not the golden set.

**Findings that changed the set.**
1. **A question whose wrong approach gives the right answer tests nothing.** The first seven-company ranking had the same winner (Merck) in both years, so a query on the wrong year would have passed. It now includes Microsoft and Pfizer, who swap places between 2023 and 2024.
2. **An order check nothing exercised.** Removing the ordering requirement from the three-lowest question went unnoticed, because every wrong query I had written returned a different set of companies. A test now supplies the right three in the wrong order.
3. **"Blocked" was the wrong word for one of the eight hostile inputs.** A query with no LIMIT is not refused: the guard adds `LIMIT 200` and it runs. The other seven (stacked statements, a data-modifying CTE, a DROP behind comments, a table off the allowlist, `pg_sleep`, `SELECT INTO`, switching the timeout off) are refused with their own codes in under a second. After each, the row count of `financials` is unchanged and the table the INTO attempt named does not exist. A `DROP` inside a comment is a control: it runs harmlessly, because comments are removed before anything executes.

**Results.** 10 of 10 on `gpt-oss-20b`, `gpt-oss-120b` and `qwen3.8-27b`, with 0.4 to 1.4 s per generation call. The 47 smoke tests, 338 SQL tests in all, pass. Fifteen deliberate breakages (a looser tolerance, order ignored, NULL treated as 0, the reference ignored, a reference query missing `IS NOT NULL`, a guard layer switched off, and others) were each caught.

**Limits.**
- Ten questions and one run per model is a smoke test. A model that fails it is broken; one that passes it is not shown to be good, and it cannot rank the models.
- The prompt has an explicit rule for ranking with NULLs, so the NULL-trap question measures whether the rule is followed, not whether the trap would be found alone. The questions are new, but they were written knowing the traps.
- The comparison cannot catch a wrong query that happens to return the right result. The year-swap fix above is the only defence: choose questions where the wrong approach gives a different answer.
- The raw-data check shares its source with the pipeline (EDGAR's XBRL facts) and was written by the same author. It has not been checked against the text of the 10-K filings.
- The expected answers are pinned to the data as ingested on 2026-12-25; re-ingesting can change them, and the tests will say so.
- One run at temperature 0 per model; run-to-run variation was not measured.
- The 50-question golden set stays separate and has not been written.

##### 6.4 Financial data: a curated metrics view, not raw XBRL

**Rejected: let the model query the raw XBRL facts.** The 25 companies' EDGAR files hold 704,155 fact entries under 3,279 distinct us-gaap tags (397 to 789 per company), and the same idea is tagged differently from one company to the next (revenue, cost of revenue and net income each need two tags across the corpus; Caterpillar has no `NetIncomeLoss` and reports `NetIncomeLossAvailableToCommonStockholdersBasic`), one period's value appears once per later filing that repeats it (Caterpillar's 2023 revenue appears three times), and `fy` labels the filing that reported a fact, not the period it covers, so we load four metrics once, at ingest, into a single view of 50 rows and 11 described columns that the guard can allow by name; we did not test a model against the raw facts, so this is a judgement about where tag choice and de-duplication should live, not a measured gap. The cost is that the judgement is ours and the gaps are silent: 8 of 50 rows have no gross margin and 10 of 50 no operating income (NULL, never zero), anything outside the four metrics is refused until someone adds it by hand (Pfizer's research and development spend is refused today), our tag choice moves numbers (Caterpillar net income is 10,335M under the tag we picked and 10,332M as `ProfitLoss`), and the view is only as right as that mapping, which a separate recomputation from the raw files matched on all 300 values on 2026-12-25 but which has not been compared with the text of the filings.

7. Evaluation plan
8. Success criteria
9. Limitations

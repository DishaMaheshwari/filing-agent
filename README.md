## FilingAgent

Answers analyst-grade questions about public companies by routing between
SEC filing narrative and XBRL financial data — with a citation on every claim.

![CI](https://github.com/DishaMaheshwari/filing-agent/actions/workflows/ci.yml/badge.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> 🚧 **In progress** — building in public, shipping 25 Dec 2026.
> [Design doc](docs/Design.md) · Live demo: _coming Day 13_

---

## The problem

Equity analysts cover 15–20 companies and defend a rating with evidence from
filings. The questions that decide a rating change are often mismatches —
margin compressing with no change in risk language, or a new risk factor
appearing before the numbers move. Answering that means joining two sources:
the narrative disclosure in the filing text, and the reported figures in
tagged XBRL data. One retrieval call cannot do it; one SQL query cannot either.

## How it works

```mermaid
flowchart LR
  A[SEC EDGAR 10-K] --> B[Section parser<br/>Item 1A, Item 7]
  A2[XBRL companyfacts] --> C[(Postgres<br/>financials)]
  B --> D[Section-aware chunking]
  D --> E[(pgvector)]
  D --> F[(BM25)]
  Q[Analyst question] --> G[Agent loop]
  G -->|tool| H[Text2SQL]
  G -->|tool| I[Hybrid retrieval<br/>+ rerank]
  G -->|tool| J[Compare / compute]
  H --> C
  I --> E
  I --> F
  G --> K{Enough evidence?}
  K -->|no| L[Abstain + say what is missing]
  K -->|yes| M[Answer + citations]
```

## Results

_Populated Day 9. Evaluated against a 50-question stratified suite._

| System | Recall@5 | Tool accuracy | Faithfulness | Abstention F1 | $/query | p95 |
|---|---|---|---|---|---|---|
| BM25 only | — | — | — | — | — | — |
| Dense only | — | — | — | — | — | — |
| Single-shot RAG | — | — | — | — | — | — |
| **FilingAgent** | — | — | — | — | — | — |

## Quickstart

```bash
cp .env.example .env     # add one LLM API key
docker compose up
```

### Local setup (ingestion and search)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build; skip if you have CUDA torch
pip install -e ".[dev]"
python scripts/ingest.py --ticker MSFT                # financials, sections, chunks, embeddings
python scripts/ask.py "How does Microsoft describe cloud revenue growth?" --ticker MSFT --fy 2024
```

Embeddings use `BAAI/bge-base-en-v1.5` (768 dimensions, normalised, cosine similarity). The model
is downloaded once into `data/models/`; every later run is offline. Queries are embedded with
bge's instruction prefix and documents without it. That asymmetry lives in `src/filing_agent/embed.py`.

## Documentation

- [Design doc](docs/Design.md) — problem, users, architecture, decisions, rejected alternatives
- [Evaluation methodology](docs/EVALUATION.md) — golden set construction, metrics, baselines
- [Failure analysis](docs/FAILURES.md) — what breaks, why, and what I fixed

## Limitations

Scoped to 25 companies across 2 fiscal years. Full list in the design doc.

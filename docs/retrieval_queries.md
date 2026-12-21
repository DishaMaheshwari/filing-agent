# Retrieval seed queries

Ten questions with known answers, taken from the 10-K filings already cached in `data/raw/filings/`. They are the seed of the golden set: small enough to read by hand, varied enough to show where dense, keyword and fused retrieval each win or lose.

**Verified:** for every query, the chunk's exact character range was re-read from the cached HTML (`html_to_txt`), compared with the stored chunk text, and the evidence sentence was found inside it. All 10 passed.

## How to read this file

- **Type.** `exact-term` queries contain a rare word or number that appears in the answer (a keyword retriever should win). `paraphrase` queries use different words from the filing (the dense retriever has to carry them). `mixed` needs both.
- **Filters.** Every query is meant to be asked with `ticker` and `fiscal_year` set, because that is what the agent will know from the question. The `item` is shown for reference only; do not filter on it.
- **Fiscal year** is the company's own label (see the period end shown for each).
- **Durable anchors.** `chunk_id` values change if a section is re-chunked. The accession number, the character offsets and the evidence quote are what identify the answer in the filing. If a chunk id stops resolving, find the chunk whose text contains the quote.
- **Scoring.** A query is a **hit@k** if any acceptable chunk is in the top k. Track **hit@5**, **hit@30** (the candidate set Block 3 passes onward) and the rank of the first acceptable chunk (for MRR). "Partial" chunks are listed for diagnosis and do **not** count as hits.

## Overview

| # | Type | Company, fiscal year | Item | Question |
|---|------|----------------------|------|----------|
| Q01 | exact-term | MSFT FY2024 | 7 | How much did Microsoft Cloud revenue increase in fiscal year 2024? |
| Q02 | exact-term | ORCL FY2023 | 7 | Which accounting standard drives Oracle's revenue recognition judgments, ASC 606? |
| Q03 | exact-term | ADBE FY2024 | 7 | What was the Figma termination fee Adobe incurred? |
| Q04 | exact-term | CRM FY2024 | 1A | What is the Hyperforce EU Operating Zone? |
| Q05 | exact-term | NVDA FY2024 | 1A | Which NVIDIA products are covered by the A100 and H100 export licensing requirements? |
| Q06 | paraphrase | MSFT FY2024 | 7 | How does Microsoft describe commercial cloud revenue growth? |
| Q07 | paraphrase | NVDA FY2024 | 1A | How dependent is NVIDIA's data center business on China? |
| Q08 | paraphrase | ADBE FY2024 | 1A | What risks does Adobe see in putting generative AI into its products? |
| Q09 | paraphrase | NOW FY2023 | 7 | How much contracted revenue has ServiceNow signed but not yet recognised? |
| Q10 | mixed | ORCL FY2023 | 7 | How much revenue did the Cerner acquisition add to Oracle in fiscal 2023? |

---

## Q01 · exact-term · MSFT FY2024

**Question:** How much did Microsoft Cloud revenue increase in fiscal year 2024?

**Filters:** ticker = `MSFT`, fiscal_year = `2024`  (fiscal year ended 2024-06-30)

**Expected answer:** Microsoft Cloud revenue increased 23% to $137.4 billion.

**Evidence (verbatim from the filing):**

> Microsoft Cloud revenue increased 23% to $137.4 billion.

**Answer chunk:** `0000950170-24-087843:7:0001`  
Filing: `data/raw/filings/0000950170-24-087843.htm`, Item 7, characters 164846–166703 of `html_to_txt(...)`.

**Why it is here:** The product name "Microsoft Cloud" plus a figure. Keyword search should rank this chunk first.

```
python scripts/ask.py "How much did Microsoft Cloud revenue increase in fiscal year 2024?" --ticker MSFT --fy 2024
```

## Q02 · exact-term · ORCL FY2023

**Question:** Which accounting standard drives Oracle's revenue recognition judgments, ASC 606?

**Filters:** ticker = `ORCL`, fiscal_year = `2023`  (fiscal year ended 2023-05-31)

**Expected answer:** ASC 606, Revenue Recognition from Customers. The most critical judgments are determining distinct performance obligations and evaluating the standalone selling price (SSP) for each.

**Evidence (verbatim from the filing):**

> The most critical judgments required in applying ASC 606, Revenue Recognition from Customers, and our revenue recognition policy relate to the determination of distinct performance obligations and the evaluation of the standalone selling price (SSP) for each performance obligation.

**Answer chunk:** `0000950170-23-028914:7:0010`  
Filing: `data/raw/filings/0000950170-23-028914.htm`, Item 7, characters 173253–174959 of `html_to_txt(...)`.

**Why it is here:** A rare token ("ASC 606" occurs in exactly one of the 1,009 chunks). The spec's own example of what dense retrieval blurs.

```
python scripts/ask.py "Which accounting standard drives Oracle's revenue recognition judgments, ASC 606?" --ticker ORCL --fy 2023
```

## Q03 · exact-term · ADBE FY2024

**Question:** What was the Figma termination fee Adobe incurred?

**Filters:** ticker = `ADBE`, fiscal_year = `2024`  (fiscal year ended 2024-11-29)

**Expected answer:** A $1 billion termination fee in fiscal 2024; it was the main reason operating expenses rose 19% to $12.41 billion.

**Evidence (verbatim from the filing):**

> primarily due to the $1 billion Figma termination fee incurred in fiscal 2024

**Answer chunk:** `0000796343-25-000004:7:0011`  
Filing: `data/raw/filings/0000796343-25-000004.htm`, Item 7, characters 193944–195423 of `html_to_txt(...)`.

**Why it is here:** A proper noun ("Figma") that appears in 4 chunks per year. The right chunk is the one with the fee amount.

```
python scripts/ask.py "What was the Figma termination fee Adobe incurred?" --ticker ADBE --fy 2024
```

## Q04 · exact-term · CRM FY2024

**Question:** What is the Hyperforce EU Operating Zone?

**Filters:** ticker = `CRM`, fiscal_year = `2024`  (fiscal year ended 2024-01-31)

**Expected answer:** Launched by Salesforce in March 2023, it is designed to store and process customer data solely within the EU. It may help attract EU customers but can increase the cost and complexity of supporting them.

**Evidence (verbatim from the filing):**

> In March 2023, Salesforce launched the Hyperforce EU Operating Zone, which is designed to enable storage and processing of customer data solely within the EU.

**Answer chunk:** `0001108524-24-000005:1A:0043`  
Filing: `data/raw/filings/0001108524-24-000005.htm`, Item 1A, characters 122799–124560 of `html_to_txt(...)`.

**Why it is here:** A product name found in exactly one chunk in the whole corpus.

```
python scripts/ask.py "What is the Hyperforce EU Operating Zone?" --ticker CRM --fy 2024
```

## Q05 · exact-term · NVDA FY2024

**Question:** Which NVIDIA products are covered by the A100 and H100 export licensing requirements?

**Filters:** ticker = `NVDA`, fiscal_year = `2024`  (fiscal year ended 2024-01-28)

**Expected answer:** The A100 and H100 integrated circuits, DGX or any other systems or boards that incorporate A100 or H100 circuits. The requirement also covers future chips above certain performance thresholds.

**Evidence (verbatim from the filing):**

> specifically impact our A100 and H100 integrated circuits, DGX or any other systems or boards which incorporate A100 or H100 integrated circuits

**Answer chunk:** `0001045810-24-000029:1A:0048`  
Filing: `data/raw/filings/0001045810-24-000029.htm`, Item 1A, characters 136783–138081 of `html_to_txt(...)`.

**Why it is here:** Model names. Several nearby chunks discuss export controls in general, only this one names the products.

```
python scripts/ask.py "Which NVIDIA products are covered by the A100 and H100 export licensing requirements?" --ticker NVDA --fy 2024
```

## Q06 · paraphrase · MSFT FY2024

**Question:** How does Microsoft describe commercial cloud revenue growth?

**Filters:** ticker = `MSFT`, fiscal_year = `2024`  (fiscal year ended 2024-06-30)

**Expected answer:** Microsoft Cloud revenue increased 23% to $137.4 billion (the filing says "Microsoft Cloud", not "commercial cloud"). Azure and other cloud services grew 30%.

**Evidence (verbatim from the filing):**

> Microsoft Cloud revenue increased 23% to $137.4 billion.

**Answer chunk:** `0000950170-24-087843:7:0001`  
Filing: `data/raw/filings/0000950170-24-087843.htm`, Item 7, characters 164846–166703 of `html_to_txt(...)`.

**Partial only (related, but does not contain the answer):** `0000950170-24-087843:7:0006`

**Why it is here:** KNOWN DENSE MISS (seen on 2026-12-20): dense retrieval returned metric definitions and non-GAAP text and not this chunk. 7:0006 defines the metric but gives no numbers, so it is related but not a hit.

```
python scripts/ask.py "How does Microsoft describe commercial cloud revenue growth?" --ticker MSFT --fy 2024
```

## Q07 · paraphrase · NVDA FY2024

**Question:** How dependent is NVIDIA's data center business on China?

**Filters:** ticker = `NVDA`, fiscal_year = `2024`  (fiscal year ended 2024-01-28)

**Expected answer:** China fell from 19% of Data Center revenue in fiscal 2023 to 14% in fiscal 2024, and was only a mid-single-digit percentage in Q4 of fiscal 2024.

**Evidence (verbatim from the filing):**

> Our sales to China decreased as a percentage of total Data Center revenue from 19% in fiscal year 2023 to 14% in fiscal year 2024.

**Answer chunk:** `0001045810-24-000029:1A:0022`  
Filing: `data/raw/filings/0001045810-24-000029.htm`, Item 1A, characters 96042–98070 of `html_to_txt(...)`.

**Also correct (the same sentence appears again in Item 7, so these chunks count as hits):** `0001045810-24-000029:7:0004`, `0001045810-24-000029:7:0005`

**Why it is here:** Shares only common words ("China", "data center") with the answer, and dozens of chunks discuss China and export controls. Nothing in the question is a rare token; the retriever must pick the chunk that gives the percentage ("dependent" vs "decreased as a percentage").

```
python scripts/ask.py "How dependent is NVIDIA's data center business on China?" --ticker NVDA --fy 2024
```

## Q08 · paraphrase · ADBE FY2024

**Question:** What risks does Adobe see in putting generative AI into its products?

**Filters:** ticker = `ADBE`, fiscal_year = `2024`  (fiscal year ended 2024-11-29)

**Expected answer:** Reputational harm, liability and additional costs from social, ethical and operational issues with AI, and incidents that could impair public acceptance of AI solutions.

**Evidence (verbatim from the filing):**

> Issues relating to the development and use of AI, including generative AI, in our offerings may result in reputational harm, liability and adverse financial results.

**Answer chunk:** `0000796343-25-000004:1A:0002`  
Filing: `data/raw/filings/0000796343-25-000004.htm`, Item 1A, characters 103585–104739 of `html_to_txt(...)`.

**Why it is here:** Risk-factor language; many chunks mention AI, so this tests precision, not just recall.

```
python scripts/ask.py "What risks does Adobe see in putting generative AI into its products?" --ticker ADBE --fy 2024
```

## Q09 · paraphrase · NOW FY2023

**Question:** How much contracted revenue has ServiceNow signed but not yet recognised?

**Filters:** ticker = `NOW`, fiscal_year = `2023`  (fiscal year ended 2023-12-31)

**Expected answer:** Remaining performance obligations were $18.0 billion at December 31, 2023 (48% of it current, i.e. due within 12 months), up 29% from a year earlier.

**Evidence (verbatim from the filing):**

> As of December 31, 2023, our RPO was $18.0 billion, of which 48% represented cRPO.

**Answer chunk:** `0001373715-24-000030:7:0003`  
Filing: `data/raw/filings/0001373715-24-000030.htm`, Item 7, characters 147818–149626 of `html_to_txt(...)`.

**Partial only (related, but does not contain the answer):** `0001373715-24-000030:7:0002`

**Why it is here:** The query never says "RPO" or "remaining performance obligations". Another chunk (7:0002) defines the term but has no figure, so a wrong top hit is plausible.

```
python scripts/ask.py "How much contracted revenue has ServiceNow signed but not yet recognised?" --ticker NOW --fy 2023
```

## Q10 · mixed · ORCL FY2023

**Question:** How much revenue did the Cerner acquisition add to Oracle in fiscal 2023?

**Filters:** ticker = `ORCL`, fiscal_year = `2023`  (fiscal year ended 2023-05-31)

**Expected answer:** Cerner contributed $3.6 billion to the cloud and license business's revenues in fiscal 2023 (reported currency).

**Evidence (verbatim from the filing):**

> Cerner contributed $3.6 billion to our cloud and license business

**Answer chunk:** `0000950170-23-028914:7:0031`  
Filing: `data/raw/filings/0000950170-23-028914.htm`, Item 7, characters 205673–207326 of `html_to_txt(...)`.

**Why it is here:** "Cerner" appears in 21 chunks for FY2023. Keyword search alone can't tell them apart, so the number and the "revenue" context must decide.

```
python scripts/ask.py "How much revenue did the Cerner acquisition add to Oracle in fiscal 2023?" --ticker ORCL --fy 2023
```

---

## What this set does not cover

- **INTC is excluded.** None of its sections passed validation (`too_short`), so it has no chunks.
- **Only 6 companies are loaded:** ADBE, CRM (FY2024 only), MSFT, NOW, NVDA, ORCL. The other 18 have no chunks.
- **Only Items 1A and 7 are ingested.** Questions about the business description (Item 1), such as product lines or `CUDA`, have no answer in the corpus.
- **No questions that need several chunks, a comparison across years, or an XBRL number.** Those belong to the agent's evaluation, not to retrieval.
- **Selection bias.** Q06 was chosen because dense retrieval failed on it. A set built partly from failures will look worse than average, which is fine for finding problems and wrong as a headline score.
- **Written by Claude from the filings, not by you.** Read each answer against the quote before relying on it as ground truth.

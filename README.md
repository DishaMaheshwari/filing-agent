# filing-agent

1. Problem

Sell-side and buy-side equity analysts cover 15–20 companies each and have to defend a rating with evidence from the filings. One of the questions that most often decides a rating change is whether a company's disclosed risks moved in step with its profitability — because the interesting cases are the mismatches: margin compressing with no corresponding change in risk language, or a new risk factor appearing before the numbers deteriorate. Answering it today means reading hundreds of pages of narrative disclosure and separately pulling financial figures out of statements, per company, and the workload is bursty: during earnings season hundreds of filings land inside a two-week window while the market is already repricing. The difficulty is not document length. It is that the question decomposes into two sub-questions whose answers live in different places — the risk language in the filing's narrative sections, the margin in the tagged XBRL financial data — and the answer only exists once those two results are aligned to the same periods and joined. That decomposition, tool selection and join is what an agent does and a single retrieval call cannot, and grounding every claim in a cited filing section is what makes the output defensible enough to put in a note.

2. Who it's for, and non-goals
3. Three example questions
4. Data
5. Architecture
6. Design decisions and rejected alternatives
7. Evaluation plan
8. Success criteria
9. Limitations

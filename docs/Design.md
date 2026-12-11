# Design


## 2. Users and non-goals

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

# BankOps Process Intelligence: findings on real loan-application data

**Data:** BPI Challenge 2017. These are real loan applications from a Dutch financial institution, Jan 2016 to Feb 2017: 31,509 applications, 1,202,267 events and 149 resources, published by 4TU.ResearchData under CC BY 4.0. The downloaded file is checked against its SHA-256 checksum. All 9 integrity checks pass, and the event and case totals match the published counts. Every number below is produced by the code in `src/` and written to `data/processed/`.

**Decision question:** Funded loans take a median of 14.8 days. Where does that time go, and which change would shorten it?

## 1. What the process looks like
- **Outcomes:** 17,228 funded, 10,431 cancelled, 3,752 denied, and 98 still open at the end of the log.
- **Cancellation timing:** Cancelled cases have a median of 31.6 days. That clusters around 30 days, which is consistent with offers expiring. The most common path of all (21.7% of applications) is an offer that is sent and never returned.
- **Variants:** There are 102 application-level paths. The top 5 cover 53.5% of cases.
- **Discovered model:** The Inductive Miner model (noise 0.2) has fitness 0.9995 and precision 0.926.
- **Conformance:** I compared cases against a reference process with one validation pass. Token-replay fitness is 0.934, and 62.1% of closed cases fit it exactly. Of the 15,237 non-fitting cases, 14,958 (98.2%) are incomplete-files loops. Almost all deviation from the reference process is document rework.
- **Rework rate:** 47.6% of applications had at least one incomplete-files round.

## 2. Where the time goes (funded cases)
| Phase | Share of elapsed time | Median |
|---|---|---|
| Offer sent until logged as returned | 54.5% | 186.9 h |
| Validation passes until the decision | 24.6% | 73.7 h |
| Waiting for resubmitted documents | 13.1% | 4.8 h |
| Application until the first offer | 7.8% | 20.7 h |
| *Hands-on bank work (overlaps the phases above)* | *0.2%* | *0.56 h* |

Elapsed time is almost entirely waiting. Hands-on work is a median of 33 minutes per funded case.

## 3. Measurement validity: what the timestamps can and can't support
- **The "returned" timestamp:** 68.9% of the 23,305 `O_Returned` events are logged within 60 seconds of an employee picking up validation work. The "returned" timestamp mostly records when the bank *opened* the paperwork, not when the customer sent it. The largest phase therefore mixes customer time with the bank's intake backlog, and the log can't separate the two.
- **Duration as a measure of effort:** Case duration correlates only weakly with hands-on bank work (Spearman ρ = 0.27). It's a reasonable customer-experience KPI but a poor proxy for staff effort or productivity.
- **Consequence:** Any claim that "customers are slow" or "the bank is slow" about the offer-return phase needs data the log doesn't have, such as postal or upload receipt times.

## 4. Competing explanations for slow funded cases (regression)
Model: OLS on log(duration), n = 14,776 funded cases created Feb–Nov 2016, HC3 robust errors, month fixed effects, R² = 0.233. Jan 2016 is excluded because the log starts empty, which understates the open-case load. Dec 2016 onward is excluded because slow cases may not have closed before the log ends.

| Explanation | Evidence | R² lost if dropped |
|---|---|---|
| **H1 Incomplete files** | 1 round: **+26.2%** (95% CI 23.4 to 29.0); 2+ rounds: **+66.0%** | **0.083** |
| **H3 Product mix** | e.g. "remaining debt home" +45.8%, "existing loan takeover" +22.7%; multiple offers +28.3% | 0.063 |
| **H2 Bank capacity** (open cases at creation) | +0.95% per 100 open cases (p = 0.004), **but 0.18% and p = 0.61 in median regression** | 0.0004 |

- **Confounding:** The naive estimate for one incomplete round is +31.7%. Controlling for product mix and channel shrinks it to +26.2%.
- **Assumption checks:**
  - Residuals are heteroskedastic (Breusch-Pagan p < 1e-69), which is why I use HC3 errors.
  - Residuals are left-skewed and heavy-tailed (skew −1.91, kurtosis 22.7). That is why I ran the median regression, which confirms H1 (+24.2%, +67.3%) but not H2.
  - VIFs are at most 1.19, so collinearity isn't a concern.
- **Direct capacity check:** On a purely bank-side queue (time until a "complete application" work item is picked up, n = 25,236), waits rise 2.4% per 100 open cases (p = 0.002). The pattern isn't monotonic across load deciles (`figures/queue_vs_load.png`).
- **Verdict:** Document completeness is the strongest and most robust driver. Capacity effects are small and fragile, and open-case load is only a proxy, because the log has no staffing data.

## 5. Evaluating an operational change
**Natural experiment, June 2016 load shock:** Monthly applications jumped about 45% and stayed high. BPIC 2017 documents no policy change, so I treat this as a load shock, not an intervention.
- **Design:** Difference-in-differences, Feb–May vs Jul–Oct, comparing rework cases with non-rework cases. Standard errors are clustered by creation week.
- **Result:** Cases without rework became **15.4% slower** after the shock. Rework cases were *not* hit harder: DiD −3.9% (95% CI −11.4 to +4.2, p = 0.33).
- **Pre-trends:** Not rejected (joint F p = 0.40; `figures/did_event_study.png`).
- **Caveats:** The post period overlaps Dutch summer holidays, so the 15.4% isn't attributed to load alone. The rework share among funded cases also moved (69.8% → 74.8%).

**Designed experiment, intake completeness checklist:** The analysis points to this intervention. I sized an A/B test using the real variance:

| Primary metric | Detectable effect | n per arm | Weeks at ~2,700 applications/month |
|---|---|---|---|
| Rework rate (baseline 47.6%) | −5 pp | 1,554 | 5.0 |
| Funded-case duration | −5% | 4,140 | 13.4 |

Rework rate is the better primary metric: it is closer to the mechanism and much faster to read.

## 6. Non-linear effects: queueing simulation
I built a SimPy model of the validation team, using real inputs:
- 16.3 jobs per working hour.
- Hands-on time with mean 0.24 h and a heavy tail (CV 2.76).
- 43.7% of validations are repeat passes.

With exponential service, the simulator matches the exact Erlang C result to within 1.7%. Waits stay below 0.1 h up to about 65% utilization, then climb to 1.9 h at 93% and 4.7 h at 97%. Halving incomplete files removes about 22% of validation arrivals. That saves about 0.06 h of waiting at 58% utilization but about 4.3 h at 97%. The same change matters far more when the team is busy.

The model has two important caveats:
- The log doesn't show how many people are dedicated to validation. A median of 15 people touch validation per weekday, but they also do other work. Staffing is therefore swept as a parameter, and the model shows the *shape* of the response, not a forecast of actual waits.
- The scenario assumes each incomplete-files round removed takes away one validation pass.

## 7. Recommendation
1. **Pilot an intake completeness checklist**, randomized per application, with rework rate as the primary metric (about 5 weeks to detect −5 pp). Duration is the secondary metric (about 13 weeks for −5%).
2. **Don't add validation staff based on this evidence.** The capacity signal is weak. Revisit it if the team is known to run above ~80% utilization.
3. **Fix the measurement first:** log when returned paperwork actually arrives. Without that timestamp, the largest phase (54.5% of elapsed time) can't be attributed to either the customer or the bank.

## Supporting work
- **SQL:** DuckDB recomputes outcomes, rework rate, durations, variants and resubmission waits directly from raw Parquet. All 7 checks match the pandas/PM4Py pipeline exactly, down to every case's duration.
- **Assistant:** An evidence-grounded RAG assistant with BAAI/bge-small-en-v1.5 embeddings. Results are in `data/processed/rag_eval.json`. The answers were generated by the extractive fallback because no API key was available; the Claude generation path has not been run.
  - 30/30 case answers name the correct largest phase and are grounded.
  - Retrieval on a **held-out** question set: hit@1 8/12, hit@3 10/12.
  - 5/5 unknown case IDs abstained, and 5/5 employee-ranking questions refused with 0 false refusals.
  - 42/42 deliberately corrupted answers were blocked.
- **Psychometrics:** For the survey side of mixed-methods work, I checked reliability on the public SAPA Big Five items (n ≈ 2,700). α = 0.70, 0.73, 0.76, 0.81 and 0.60 for A/C/E/N/O. Skipping reverse-keying drops conscientiousness α to −0.29, which shows why scoring checks come before analysis. Openness (α 0.60, weakest item-rest r = 0.22) would need revision before use.

## Limitations
- One institution and one year. A cancellation is partly a customer choice, so I studied duration on funded cases only. That excludes slow cases that were abandoned.
- Open-case load is a proxy for capacity, because the log contains no staffing or shift data.
- 1.4% of funded cases have overlapping phase windows, for example a resubmission during the offer-return window.
- Resource IDs are present but are deliberately not analysed per person. The log can't separate a person's speed from the work they were assigned.

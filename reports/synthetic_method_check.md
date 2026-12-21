# Day 2 — Process discovery findings

**Data:** 1,000 synthetic banking applications, 4,746 events, 7 activities, each event with start and complete timestamps. Produced by `src/generate_data.py` (seed 42); 10/10 validation checks pass.

> **Read this first.** The generator deliberately plants the rework loop, the manual-review step and their delays. Everything below shows that the method *recovers* those mechanisms correctly. None of it is evidence about real banking operations.

## 1. Discovered process
- Inductive Miner model (`figures/discovered_petri_net.png`) has token-replay fitness **1.000** and precision **0.999** against the log. It recovers the rework loop (Document Verification ⇄ Request Missing Documents) and manual review as an optional step.
- **15 distinct variants**. The top 3 cover **74.7%** of cases. The happy path (Received → Verification → Risk → Approval) accounts for **51.2%**, with a median duration of 140 min.

## 2. Where the time goes
| Activity | Share of all case time | Median wait before | Median service |
|---|---|---|---|
| Document Verification | 52.0% | 18.4 min | 25.5 min |
| Risk Assessment | 20.5% | 13.0 min | 38.6 min |
| Manual Review | 12.3% | 36.2 min | 58.4 min |

The activity table blames **Document Verification**, which is misleading. The hand-off table (`handoffs_directly_follows.csv`) shows the time actually sits in the wait between *Request Missing Documents* and the next verification pass: a **403 min median wait**, compared with roughly 13 min for every other internal hand-off. That one hand-off accounts for **34.5%** of all case time, even though it occurs in only 18.1% of cases. In other words, the bottleneck is the **customer resubmission wait**, not verification staff capacity.

## 3. Conformance against the reference process
Reference model: Received → Verification → Risk → (optional Manual Review) → Approval | Rejection (`figures/reference_model_petri_net.png`).
- Token-replay log fitness **0.966**; 81.9% of traces fit perfectly. Mean alignment fitness is **0.961**.
- All **181** non-conforming cases are rework cases. The only deviations are 214 unexpected *Request Missing Documents* moves and 214 unexpected repeat *Document Verification* moves. There are no skipped steps or out-of-order decisions.

## 4. Duration comparisons (association, not causation)
| Group | n | Median with | Median without | Difference (95% bootstrap CI) |
|---|---|---|---|---|
| Rework | 181 / 819 | 704.6 min | 158.0 min | +546.6 min (508.3 to 593.2) |
| Manual review | 318 / 682 | 275.1 min | 147.7 min | +127.5 min (113.1 to 144.2) |

Mann-Whitney p < 1e-69 for both comparisons. Rework rate by product: Mortgage 27.0%, Personal Loan 16.0%, Credit Card 11.4%.

## 5. What this would mean on real data (hypotheses to test, not conclusions)
1. Cutting incomplete submissions at intake, for example with a document checklist or upload validation, targets the largest single time sink. That is a testable intervention for Week 3, using A/B or difference-in-differences.
2. Mortgage applications rework at more than twice the credit-card rate, so a pilot would sensibly start with mortgages.
3. The manual-review queue (36 min median wait) is a second, smaller bottleneck worth monitoring.

## Limitations
- The data is synthetic and the clock runs 24/7. There are no business hours, weekends or resource capacity constraints, so queue waits do not build up under load.
- The resubmission wait is modeled as customer time. In a real log, the customer's time and the bank's follow-up time would need to be separated.
- Resource IDs are assigned at random, so resource-level analysis would only find noise. It is deliberately omitted.

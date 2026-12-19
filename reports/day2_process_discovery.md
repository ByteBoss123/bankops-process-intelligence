# Day 2 — Process Discovery, Variants, Bottlenecks, Conformance

**Data:** synthetic event log, 1,000 loan applications, 4,733 events, 7 activities (seed 42).
Every pattern below was injected by `src/generate_data.py` on purpose. These results show the
pipeline **finds known ground truth**. They say nothing about real banking operations.

Definitions: *waiting* = time from the previous event's completion to this event's start (queue
time); *processing* = start to completion of the same event; *cycle time* = first start to last
completion per case.

## 1. Headline numbers (from `data/processed/day2_summary.json`)

| Metric | Value |
|---|---|
| Distinct variants | 20 |
| Top 3 variants cover | 75.1% of cases |
| Variants needed for 80% coverage | 4 |
| Median / mean / P90 cycle time | 4.0 h / 5.9 h / 11.5 h |
| Share of total cycle time spent waiting | 65.6% |
| Cases with document rework | 16.5% |
| Cases with manual review | 31.5% |

## 2. Variants (top 5, `variants.csv`)

| # | Path | Cases | Median cycle |
|---|---|---|---|
| 1 | Received > Doc Verify > Risk > Approval | 491 | 2.9 h |
| 2 | … > Risk > Manual Review > Approval | 184 | 6.6 h |
| 3 | … > Risk > Manual Review > Rejection | 76 | 6.6 h |
| 4 | … > Doc Verify > Request Docs > Doc Verify > Risk > Approval | 68 | 7.8 h |
| 5 | Received > Doc Verify > Risk > Rejection | 60 | 3.0 h |

## 3. Bottlenecks (`transitions.csv`, `activity_stats.csv`)

| Transition | Frequency | Mean wait | Share of all waiting |
|---|---|---|---|
| Request Missing Documents → Document Verification | 221 | 342 min | **32.6%** |
| Risk Assessment → Manual Review | 315 | 187 min | 25.4% |
| Document Verification → Risk Assessment | 976 | 44 min | 18.7% |

The rework edge is 221 of 4,733 events (4.7%) yet carries about a third of all waiting time.
Ranking by **total** waiting (frequency × mean) rather than mean alone is what surfaces this:
a slow but rare edge and a fast but common edge can both matter.

Resource view (`resource_stats.csv`): Risk Assessment takes a mean 60.4 min with E004 vs 41.2 min
with E005 (526 vs 468 events). This is the injected 1.5× slowdown, recovered.

## 4. Conformance (`conformance_cases.csv`)

The policy model was **written by hand from the process description**, not discovered from the
data, so deviations are measured against intended policy:

```
->( Application Received, *( Document Verification, Request Missing Documents ),
    Risk Assessment, X( tau, Manual Review ), X( Approval, Rejection ) )
```

Alignment-based results: 976 / 1,000 cases conform (97.6%); log fitness 0.997; precision 0.999.
Deviations: 18 cases skipped Document Verification, 6 cases reached a decision with no Risk
Assessment. A test (`tests/test_pipeline.py`) confirms the flagged set matches the injected
deviating cases exactly.

## 5. Five evidence-based observations (no causal claims)

1. Cases with any document rework have a median cycle time of 10.9 h vs 3.5 h without
   (165 vs 835 cases). Rework co-occurs with longer cases; this log alone does not show it causes them.
2. Cases that went through Manual Review have a median 7.0 h vs 3.2 h (315 vs 685 cases).
   Manual Review's queue wait (median 145 min) is longer than its hands-on time (mean 60 min).
3. Waiting, not processing, is most of the elapsed time (65.6%). Effort to speed up hands-on
   work would address the smaller share.
4. Mortgages enter Manual Review more often (43% vs 28–32% for other types) and have the highest
   median cycle time (4.5 h). Application type is a possible confounder for any manual-review comparison.
5. 2.4% of cases bypass a required control step. In a real bank this would be a compliance
   question first, an efficiency question second.

## 6. Limitations

- Synthetic data: every finding was planted. The value is the method and the checks, not the numbers.
- No working-hours calendar: waits run on wall-clock time, so overnight gaps would inflate real data.
- One resource per event; no handover or batching behaviour is modelled.
- PM4Py's performance-DFG labels (`dfg_performance.png`) use its own timing between events and can
  differ slightly from the queue-wait tables above; the tables are the numbers to cite.

## Figures
- `figures/dfg_frequency.png` — directly-follows graph, frequencies
- `figures/dfg_performance.png` — directly-follows graph, mean times
- `figures/discovered_petri_net_im_0.2.png` — Inductive Miner, noise threshold 0.2
- `figures/policy_model_petri_net.png` — hand-written policy model used for conformance

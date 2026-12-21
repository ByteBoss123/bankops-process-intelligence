# Tableau dashboard spec

Data source: the CSVs in `data/tableau/` (Text file connections; join `cases.csv` to nothing; the others are standalone).

## Dashboard 1: Where the time goes
| Sheet | Source | Build |
|---|---|---|
| KPI tiles | cases.csv | COUNTD(case_id); funded share = SUM(IIF([outcome]="Funded",1,0))/COUNT([case_id]); MEDIAN(duration_days) filtered to Funded; AVG(INT([rework])) |
| Phase breakdown | funded_phase_hours_long.csv | Bar: SUM(hours) by phase, as percent of total (quick table calc: percent of total) |
| Monthly trend | cases.csv | Line: created_month × MEDIAN(duration_days), colour = rework; reference line at 2016-06 |
| Duration by loan goal | cases.csv | Box plot of duration_days by loan_goal, Funded only |

Filters: outcome, application_type, loan_goal, created_month (apply to all using this data source).

## Dashboard 2: Process and conformance
| Sheet | Source | Build |
|---|---|---|
| Top variants | bpic_variants.csv | Bar: cases by variant (top 10 via rank filter), colour = outcome, tooltip median_duration_days |
| Pareto | bpic_variants.csv | Line: cumulative_share by rank |
| Process map | image | Image object: reports/figures/bpic_process_map_performance.png |

## Dashboard 3: Evidence for decisions
| Sheet | Source | Build |
|---|---|---|
| Regression effects | regression_coefficients.csv | Dot + error bar: pct_effect with pct_ci_low/high, exclude Intercept |
| DiD event study | did_event_study.csv | Dot + error bar: coef with lo/hi by month, reference line at 0 |
| Queue vs load | queue_by_load_decile.csv | Line: wip_mid × median_queue_hours and p75_queue_hours |
| Simulation | simulation_results.csv | Line: utilisation × mean_wait_hours, colour = validators, filter scenario |

Not built here: authoring and publishing the .twbx needs Tableau Desktop or a Tableau Cloud connection, which this environment doesn't have.

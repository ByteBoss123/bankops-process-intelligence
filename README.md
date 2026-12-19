# BankOps Process Intelligence

Process mining on a **synthetic** banking loan-application event log with PM4Py: process discovery,
variant analysis, bottleneck ranking and alignment-based conformance checking against a
hand-written policy model. All data is simulated; the patterns are injected deliberately so the
analysis can be validated against known ground truth (see `src/generate_data.py`).

## Run

```
python -m pip install --user -r requirements.txt
python src/generate_data.py
python src/validate_data.py
python src/process_discovery.py
python -m pytest -q tests
```

Graphviz must be installed for the PNG process maps (`winget install Graphviz.Graphviz` on Windows).

## Structure

```
data/raw/banking_event_log.csv     4,733 events, 1,000 cases
data/processed/                    cases, variants, transitions, activity/resource stats,
                                   conformance per case, day2_summary.json
reports/day2_process_discovery.md  findings, observations, limitations
reports/figures/                   DFGs and Petri nets
src/                               generate, validate, discover
tests/test_pipeline.py             6 tests, incl. ground-truth recovery checks
```

## Status
- Day 1: event log generation and validation — done
- Day 2: discovery, variants, bottlenecks, conformance — done
- Next: statistical evaluation of delay drivers (regression controlling for application type)

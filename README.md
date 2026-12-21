# BankOps Process Intelligence

Process-intelligence study of **real loan applications** (BPI Challenge 2017: 31,509 applications, 1.2M events, a Dutch financial institution). Starting from the decision a leader needs to make, it asks where the time goes, tests competing explanations, evaluates an operational change, and sizes the experiment for the recommended fix.

**Headline:** Funded loans take a median of 14.8 days, but hands-on bank work is only 0.2% of that time. Incomplete documents are the strongest and most robust driver of delay: one rework round adds +26% and two or more add +66%. Capacity effects are small and fragile. The recommendation is to pilot an intake completeness checklist (a 5-week A/B test) and to fix a timestamp that currently mixes customer time with bank backlog. Full write-up: [`reports/findings.md`](reports/findings.md).

## What's in it
| Area | Method | Script |
|---|---|---|
| Ingest and validation | XES → Parquet, SHA-256 check, 9 integrity checks | `ingest_bpic2017.py`, `validate_bpic.py` |
| Process mining | PM4Py Inductive Miner, variants, performance DFG, alignment-based conformance vs. a reference model | `discovery_bpic.py` |
| Time decomposition | Work-item lifecycle parsing (queue vs. hands-on), customer vs. bank phases | `build_cases.py` |
| Regression | statsmodels OLS on log duration, HC3, Breusch-Pagan, Jarque-Bera, VIF, median-regression robustness, drop-one R² for competing explanations | `regression_bpic.py` |
| Operational change | Difference-in-differences with event study (June 2016 load shock); A/B power analysis | `intervention_bpic.py` |
| Non-linear effects | SimPy M/G/c model from real inputs, verified against exact Erlang C | `simulate_validation.py` |
| SQL | DuckDB recomputation, asserted equal to pandas/PM4Py | `sql_layer.py` |
| GenAI | RAG assistant: bge-small embeddings, Claude generation (optional), grounding checker, responsible-use guard, evaluation with a held-out set | `rag_assistant.py`, `eval_rag.py` |
| Measurement validity | Timestamp validity, KPI validity, Cronbach's α on public survey data | `measurement_validity.py` |
| BI | Tableau-ready extracts + dashboard spec | `tableau_extracts.py`, `reports/tableau_dashboard_spec.md` |
| Method check | Synthetic log with planted patterns; pipeline recovers them | `src/synthetic/` |

## Run (Windows PowerShell)
```
python -m pip install --user -r requirements.txt
python run_all.py --reingest      # downloads ~30 MB, then runs every step (~3 min)
python -m pytest -q               # 14 tests
python src/rag_assistant.py "Why did Application_1582681038 take so long?"
```
- To have Claude write the assistant's answers, set `$env:ANTHROPIC_API_KEY` first. Without a key, it uses an extractive fallback.
- Process maps need Graphviz: `winget install graphviz`.

## Data and licences
- BPI Challenge 2017: van Dongen, B.F. (2017), 4TU.ResearchData, https://doi.org/10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b (CC BY 4.0).
- SAPA `bfi` items: Revelle, *psych* R package, via the Rdatasets mirror.
- PM4Py is AGPL-3.0.

## Not covered, on purpose
- **Task mining:** No public desktop or click-stream dataset is good enough, so the project doesn't claim it.
- **Per-employee analysis:** Resource IDs exist, but the log can't separate a person's speed from the work they were given. The assistant refuses these questions.
- **Live Claude generation:** Not yet evaluated, because no API key was available. The grounding checker covers that path when it is enabled.

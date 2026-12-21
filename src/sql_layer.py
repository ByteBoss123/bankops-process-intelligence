"""SQL layer: the core process metrics recomputed in DuckDB SQL straight from the
raw Parquet event table, then asserted equal to the pandas / PM4Py pipeline.

Two independent implementations agreeing is the reproducibility check.
"""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "bpic2017_events.parquet"
PROC = ROOT / "data" / "processed"
DB = ROOT / "data" / "bankops.duckdb"

SQL = {
    "events": f"""
        CREATE OR REPLACE VIEW events AS
        SELECT case_id, trim(activity) AS activity, lifecycle, "timestamp" AS ts, resource,
               event_origin, row_number() OVER () AS seq
        FROM read_parquet('{RAW.as_posix()}')""",
    "case_outcomes": """
        CREATE OR REPLACE TABLE case_outcomes AS
        WITH terminal AS (
            SELECT case_id, activity, ts,
                   row_number() OVER (PARTITION BY case_id ORDER BY ts, seq) AS rn
            FROM events WHERE activity IN ('A_Pending', 'A_Denied', 'A_Cancelled')
        ), created AS (
            SELECT case_id, min(ts) AS created FROM events GROUP BY case_id
        )
        SELECT c.case_id, c.created, t.ts AS ended,
               CASE t.activity WHEN 'A_Pending' THEN 'Funded' WHEN 'A_Denied' THEN 'Denied'
                               WHEN 'A_Cancelled' THEN 'Cancelled' ELSE 'Ongoing' END AS outcome,
               date_diff('millisecond', c.created, t.ts) / 86400000.0 AS duration_days
        FROM created c LEFT JOIN terminal t ON c.case_id = t.case_id AND t.rn = 1""",
    "rework": """
        CREATE OR REPLACE TABLE case_rework AS
        SELECT case_id, count(*) FILTER (WHERE activity = 'A_Incomplete') AS n_incomplete
        FROM events GROUP BY case_id""",
    "variants": """
        CREATE OR REPLACE TABLE variants AS
        SELECT variant, count(*) AS cases FROM (
            SELECT case_id, string_agg(activity, ' > ' ORDER BY ts, seq) AS variant
            FROM events WHERE event_origin = 'Application' GROUP BY case_id
        ) GROUP BY variant ORDER BY cases DESC""",
    "resubmission": """
        CREATE OR REPLACE TABLE resubmission AS
        WITH a AS (
            SELECT case_id, activity, ts,
                   lead(activity) OVER w AS next_act, lead(ts) OVER w AS next_ts
            FROM events WHERE activity IN ('A_Incomplete', 'A_Validating')
            WINDOW w AS (PARTITION BY case_id ORDER BY ts, seq)
        )
        SELECT case_id, sum(date_diff('millisecond', ts, next_ts)) / 3600000.0 AS resubmission_wait_hours
        FROM a WHERE activity = 'A_Incomplete' AND next_act = 'A_Validating' GROUP BY case_id""",
}

QUERIES = {
    "outcome_counts": "SELECT outcome, count(*) AS n FROM case_outcomes GROUP BY outcome ORDER BY outcome",
    "rework_rate": "SELECT avg((n_incomplete > 0)::INT) AS rework_rate FROM case_rework",
    "median_duration_by_outcome": """SELECT outcome, median(duration_days) AS median_days FROM case_outcomes
                                      WHERE outcome <> 'Ongoing' GROUP BY outcome ORDER BY outcome""",
    "top_variants": "SELECT variant, cases FROM variants ORDER BY cases DESC, variant LIMIT 10",
    "variant_count": "SELECT count(*) AS n FROM variants",
    "monthly_volume": """SELECT strftime(created, '%Y-%m') AS month, count(*) AS applications
                         FROM case_outcomes GROUP BY 1 ORDER BY 1""",
}


def run():
    con = duckdb.connect(str(DB))
    con.execute("SET TimeZone = 'Europe/Amsterdam'")
    for stmt in SQL.values():
        con.execute(stmt)
    out = {k: con.execute(q).df() for k, q in QUERIES.items()}
    resub = con.execute("SELECT * FROM resubmission").df().set_index("case_id")["resubmission_wait_hours"]
    durations = con.execute("SELECT case_id, duration_days FROM case_outcomes").df().set_index("case_id")["duration_days"]
    con.close()
    return out, resub, durations


def cross_check(out, resub, durations):
    cases = pd.read_parquet(PROC / "bpic_cases.parquet").set_index("case_id")
    var = pd.read_csv(PROC / "bpic_variants.csv")
    checks = {}
    sql_counts = out["outcome_counts"].set_index("outcome")["n"].to_dict()
    checks["outcome counts match"] = sql_counts == cases["outcome"].value_counts().to_dict()
    checks["rework rate matches"] = bool(np.isclose(out["rework_rate"].iloc[0, 0], cases["rework"].mean()))
    med_pd = cases[cases["outcome"] != "Ongoing"].groupby("outcome")["duration_days"].median()
    med_sql = out["median_duration_by_outcome"].set_index("outcome")["median_days"]
    checks["median durations match (1e-6 days)"] = bool(np.allclose(med_sql.sort_index(), med_pd.sort_index(), atol=1e-6))
    d = durations.reindex(cases.index)
    both = d.notna() & cases["duration_days"].notna()
    checks["every case duration matches (1e-6 days)"] = bool(
        np.allclose(d[both], cases.loc[both, "duration_days"], atol=1e-6) and both.sum() == cases["duration_days"].notna().sum())
    checks["variant count matches"] = int(out["variant_count"].iloc[0, 0]) == len(var)
    checks["top-10 variants match"] = out["top_variants"]["cases"].tolist() == var["cases"].head(10).tolist()
    r = resub.reindex(cases.index).fillna(0.0)
    checks["resubmission waits match per case (1e-6 h)"] = bool(np.allclose(r, cases["resubmission_wait_hours"], atol=1e-6))
    return checks


def main():
    out, resub, durations = run()
    checks = cross_check(out, resub, durations)
    for k, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {k}")
    out["monthly_volume"].to_csv(PROC / "sql_monthly_volume.csv", index=False)
    (PROC / "sql_crosscheck.json").write_text(json.dumps(checks, indent=2))
    print(out["outcome_counts"].to_string(index=False))
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()

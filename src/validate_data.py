"""Validate the event log. Exits non-zero if any check fails."""
import sys
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "banking_event_log.csv"
REQUIRED = ["case_id", "activity", "start_timestamp", "timestamp", "resource"]


def validate(df: pd.DataFrame) -> dict:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["start_timestamp"] = pd.to_datetime(df["start_timestamp"], errors="coerce")
    srt = df.sort_values(["case_id", "timestamp"])
    first = srt.groupby("case_id")["activity"].first()
    last = srt.groupby("case_id")["activity"].last()
    checks = {
        "required_columns_present": all(c in df.columns for c in REQUIRED),
        "no_missing_required": int(df[REQUIRED].isna().sum().sum()) == 0,
        "no_duplicate_rows": int(df.duplicated().sum()) == 0,
        "start_before_complete": bool((df["start_timestamp"] <= df["timestamp"]).all()),
        "every_case_starts_with_received": bool((first == "Application Received").all()),
        "every_case_ends_with_decision": bool(last.isin(["Approval", "Rejection"]).all()),
        "one_decision_per_case": bool(
            df[df["activity"].isin(["Approval", "Rejection"])].groupby("case_id").size().eq(1).all()
        ),
    }
    return checks


if __name__ == "__main__":
    df = pd.read_csv(RAW)
    print(f"Events: {len(df):,} | Cases: {df['case_id'].nunique():,} | Activities: {df['activity'].nunique()}")
    print(df["activity"].value_counts().to_string())
    results = validate(df)
    for k, v in results.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    sys.exit(0 if all(results.values()) else 1)

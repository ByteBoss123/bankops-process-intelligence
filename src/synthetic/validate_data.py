"""Validate the raw event log before any process mining. Exits non-zero on failure."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "synthetic" / "banking_event_log.csv"
REQUIRED = ["case_id", "activity", "start_timestamp", "timestamp", "resource",
            "department", "application_type", "outcome"]
START_ACT, END_ACTS = "Application Received", {"Approval", "Rejection"}


def validate(df):
    checks = {}
    checks["required columns present"] = all(c in df.columns for c in REQUIRED)
    checks["no missing values"] = int(df[REQUIRED].isna().sum().sum()) == 0
    checks["no duplicate rows"] = int(df.duplicated().sum()) == 0
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    st = pd.to_datetime(df["start_timestamp"], errors="coerce")
    checks["timestamps parse"] = ts.notna().all() and st.notna().all()
    checks["start <= complete for every event"] = bool((st <= ts).all())
    d = df.assign(timestamp=ts, start_timestamp=st).sort_values(["case_id", "timestamp"])
    prev_end = d.groupby("case_id")["timestamp"].shift()
    checks["no event starts before previous event ends"] = bool(
        (prev_end.isna() | (d["start_timestamp"] >= prev_end)).all())
    first = d.groupby("case_id")["activity"].first()
    last = d.groupby("case_id")["activity"].last()
    checks["every case starts with Application Received"] = bool((first == START_ACT).all())
    checks["every case ends in Approval or Rejection"] = bool(last.isin(END_ACTS).all())
    checks["exactly one decision per case"] = bool(
        (d[d["activity"].isin(END_ACTS)].groupby("case_id").size() == 1).all())
    checks["outcome matches final activity"] = bool(
        (d.groupby("case_id")["outcome"].first() == last).all())
    return checks


if __name__ == "__main__":
    df = pd.read_csv(RAW)
    print(f"Events: {len(df):,} | Cases: {df['case_id'].nunique():,} | "
          f"Activities: {df['activity'].nunique()}")
    print(df["activity"].value_counts().to_string(), "\n")
    results = validate(df)
    for name, ok in results.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    passed = sum(results.values())
    print(f"\n{passed}/{len(results)} checks passed")
    sys.exit(0 if passed == len(results) else 1)

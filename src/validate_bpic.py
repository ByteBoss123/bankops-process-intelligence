"""Integrity checks on the real BPIC 2017 event table. Exits non-zero on failure."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "bpic2017_events.parquet"
OUT = ROOT / "data" / "processed" / "bpic_validation.json"
LIFECYCLES = {"complete", "schedule", "start", "suspend", "resume", "ate_abort", "withdraw"}


def validate(df):
    df = df.sort_values(["case_id", "timestamp"], kind="stable")
    first = df.groupby("case_id")["activity"].first()
    term_events = df[df["activity"].isin(["A_Pending", "A_Denied", "A_Cancelled"])]
    terminal = term_events.groupby("case_id")["activity"].nunique()
    repeated = term_events.groupby("case_id").size()
    checks = {
        "published size: 1,202,267 events": len(df) == 1_202_267,
        "published size: 31,509 cases": df["case_id"].nunique() == 31_509,
        "no missing case/activity/timestamp/resource": int(
            df[["case_id", "activity", "timestamp", "resource"]].isna().sum().sum()) == 0,
        "event IDs unique": df["event_id"].is_unique,
        "lifecycle values in XES standard set": set(df["lifecycle"].unique()) <= LIFECYCLES,
        "A_ and O_ events are all 'complete'": bool(
            (df.loc[df["event_origin"] != "Workflow", "lifecycle"] == "complete").all()),
        "every case starts with A_Create Application": bool((first == "A_Create Application").all()),
        "timestamps within Jan 2016 - Feb 2017": bool(
            (df["timestamp"] >= pd.Timestamp("2016-01-01", tz="Europe/Amsterdam")).all()
            and (df["timestamp"] < pd.Timestamp("2017-03-01", tz="Europe/Amsterdam")).all()),
        "no case has conflicting outcomes (e.g. Pending and Denied)": bool((terminal <= 1).all()),
    }
    info = {
        "cases_without_terminal_state (still open at log end)": int(df["case_id"].nunique() - len(terminal)),
        "resources": int(df["resource"].nunique()),
        "cases with the same outcome logged twice (kept first)": int((repeated > 1).sum()),
    }
    return checks, info


if __name__ == "__main__":
    df = pd.read_parquet(RAW)
    df["activity"] = df["activity"].str.strip()
    checks, info = validate(df)
    for k, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {k}")
    for k, v in info.items():
        print(f"[INFO] {k}: {v}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"checks": checks, "info": info}, indent=2))
    sys.exit(0 if all(checks.values()) else 1)

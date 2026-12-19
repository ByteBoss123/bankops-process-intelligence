"""Generate a SYNTHETIC banking loan-application event log.

All data is simulated. Every pattern below is injected on purpose and is
documented here so the analysis can be checked against known ground truth:

  1. Rework loop: after Document Verification, a case may get
     "Request Missing Documents" and then re-verification (prob 0.18 first
     pass, 0.25 on later passes, max 3 loops). Customer wait before
     re-verification is long (mean 6 h).
  2. Manual Review: 30% of cases (45% for Mortgage) after Risk Assessment.
     Its queue is the slowest (mean 3 h wait).
  3. Outcome: rejection probability rises with manual review and rework.
  4. Deviations from policy (for conformance checking):
       - ~2% of cases skip Document Verification entirely.
       - ~1% of cases are approved without Risk Assessment.
  5. Resource E004 handles Risk Assessment more slowly (1.5x duration).

The unit of analysis is the application (case), not the employee.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_CASES = 1000
START = pd.Timestamp("2026-01-05 08:00")
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "banking_event_log.csv"

DEPARTMENT = {
    "Application Received": "Intake",
    "Document Verification": "Verification",
    "Request Missing Documents": "Verification",
    "Risk Assessment": "Risk",
    "Manual Review": "Risk",
    "Approval": "Decision",
    "Rejection": "Decision",
}
# (mean, sd) of hands-on processing minutes
DURATION = {
    "Application Received": (5, 2),
    "Document Verification": (25, 10),
    "Request Missing Documents": (10, 3),
    "Risk Assessment": (40, 15),
    "Manual Review": (60, 20),
    "Approval": (15, 5),
    "Rejection": (10, 4),
}
# mean queue wait (minutes) BEFORE the activity starts
WAIT = {
    "Application Received": 0,
    "Document Verification": 20,
    "Request Missing Documents": 15,
    "Risk Assessment": 45,
    "Manual Review": 180,
    "Approval": 30,
    "Rejection": 30,
}
RESOURCES = {
    "Intake": ["E001", "E002"],
    "Verification": ["E002", "E003"],
    "Risk": ["E004", "E005"],
    "Decision": ["E001", "E005"],
}
APP_TYPES = ["Personal Loan", "Auto Loan", "Mortgage"]


def build_log(n_cases: int = N_CASES, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_cases):
        case_id = f"A{i + 1:04d}"
        app_type = rng.choice(APP_TYPES, p=[0.5, 0.3, 0.2])
        t = START + pd.Timedelta(minutes=float(rng.uniform(0, 60 * 24 * 60)))

        path = ["Application Received"]
        skip_docs = rng.random() < 0.02
        rework = 0
        if not skip_docs:
            path.append("Document Verification")
            p = 0.18
            while rework < 3 and rng.random() < p:
                path += ["Request Missing Documents", "Document Verification"]
                rework += 1
                p = 0.25
        skip_risk = rng.random() < 0.01
        manual = False
        if not skip_risk:
            path.append("Risk Assessment")
            manual = rng.random() < (0.45 if app_type == "Mortgage" else 0.30)
            if manual:
                path.append("Manual Review")
        p_reject = 0.12 + 0.18 * manual + 0.08 * rework
        outcome = "Rejection" if (not skip_risk and rng.random() < p_reject) else "Approval"
        path.append(outcome)

        prev = None
        for act in path:
            wait = WAIT[act]
            if act == "Document Verification" and prev == "Request Missing Documents":
                wait = 360  # customer has to send documents back
            t += pd.Timedelta(minutes=float(rng.exponential(wait))) if wait else pd.Timedelta(0)
            dept = DEPARTMENT[act]
            res = str(rng.choice(RESOURCES[dept]))
            mu, sd = DURATION[act]
            dur = max(1.0, rng.normal(mu, sd))
            if act == "Risk Assessment" and res == "E004":
                dur *= 1.5
            start = t
            t += pd.Timedelta(minutes=float(dur))
            rows.append({
                "case_id": case_id,
                "activity": act,
                "start_timestamp": start.round("s"),
                "timestamp": t.round("s"),  # completion time
                "resource": res,
                "department": dept,
                "application_type": app_type,
                "duration_min": round(dur, 2),
                "outcome": outcome.replace("Rejection", "Rejected").replace("Approval", "Approved"),
                "rework_count": rework,
            })
            prev = act
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build_log()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df):,} events for {df['case_id'].nunique():,} cases -> {OUT}")

"""Generate a synthetic banking-application event log.

Every mechanism below (rework, manual review, delays) is a choice we made.
Any pattern "discovered" later in this log was planted here, so findings
demonstrate the method, not facts about real banking operations.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_CASES = 1000
START = pd.Timestamp("2026-01-05 08:00")
OUT = Path(__file__).resolve().parents[2] / "data" / "synthetic" / "banking_event_log.csv"

APP_TYPES = ["Mortgage", "Personal Loan", "Credit Card"]
APP_TYPE_P = [0.30, 0.40, 0.30]

# Probability that verification finds missing documents, by application type
P_MISSING = {"Mortgage": 0.28, "Personal Loan": 0.15, "Credit Card": 0.10}
P_MISSING_AGAIN = 0.20  # chance the resubmission is still incomplete
# Probability of manual review after risk assessment, by application type
P_MANUAL = {"Mortgage": 0.50, "Personal Loan": 0.30, "Credit Card": 0.15}

DEPARTMENT = {
    "Application Received": "Intake",
    "Document Verification": "Verification",
    "Request Missing Documents": "Verification",
    "Risk Assessment": "Risk",
    "Manual Review": "Risk",
    "Approval": "Decision",
    "Rejection": "Decision",
}
RESOURCES = {
    "Intake": ["E001", "E002"],
    "Verification": ["E003", "E004", "E005"],
    "Risk": ["E006", "E007", "E008"],
    "Decision": ["E009", "E010"],
}
# Service time (mean, sd) in minutes
SERVICE = {
    "Application Received": (5, 2),
    "Document Verification": (25, 10),
    "Request Missing Documents": (8, 3),
    "Risk Assessment": (40, 15),
    "Manual Review": (60, 20),
    "Approval": (15, 5),
    "Rejection": (10, 4),
}
QUEUE_MEAN_MIN = 20          # internal hand-off wait, exponential
CUSTOMER_WAIT_MEDIAN_H = 6   # customer resubmission wait, lognormal


def service_minutes(rng, activity):
    mean, sd = SERVICE[activity]
    return max(1.0, rng.normal(mean, sd))


def generate(n_cases=N_CASES, seed=SEED):
    rng = np.random.default_rng(seed)
    arrivals = START + pd.to_timedelta(
        np.cumsum(rng.exponential(45, n_cases)), unit="min"
    )
    rows = []
    for i, arrival in enumerate(arrivals):
        case_id = f"A{i + 1:04d}"
        app_type = rng.choice(APP_TYPES, p=APP_TYPE_P)
        clock = arrival
        rework = 0

        def add(activity, wait_min):
            nonlocal clock
            start = clock + pd.Timedelta(minutes=wait_min)
            end = start + pd.Timedelta(minutes=service_minutes(rng, activity))
            dept = DEPARTMENT[activity]
            rows.append({
                "case_id": case_id,
                "activity": activity,
                "start_timestamp": start,
                "timestamp": end,
                "resource": rng.choice(RESOURCES[dept]),
                "department": dept,
                "application_type": app_type,
            })
            clock = end

        def queue():
            return rng.exponential(QUEUE_MEAN_MIN)

        add("Application Received", 0)
        add("Document Verification", queue())
        p_missing = P_MISSING[app_type]
        while rng.random() < p_missing and rework < 3:
            rework += 1
            add("Request Missing Documents", queue())
            customer_wait = rng.lognormal(np.log(CUSTOMER_WAIT_MEDIAN_H * 60), 0.6)
            add("Document Verification", customer_wait)
            p_missing = P_MISSING_AGAIN
        add("Risk Assessment", queue())
        manual = rng.random() < min(0.95, P_MANUAL[app_type] + 0.10 * rework)
        if manual:
            add("Manual Review", queue() * 3)  # specialist queue is longer
        p_reject = 0.35 if manual else 0.12
        add("Rejection" if rng.random() < p_reject else "Approval", queue())
    df = pd.DataFrame(rows)
    df["outcome"] = df.groupby("case_id")["activity"].transform("last")
    return df.sort_values(["case_id", "timestamp"]).reset_index(drop=True)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df):,} events for {df['case_id'].nunique():,} cases -> {OUT}")

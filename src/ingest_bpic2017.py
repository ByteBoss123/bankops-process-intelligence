"""Convert the real BPI Challenge 2017 XES log into a Parquet event table.

Source: van Dongen, B.F. (2017) BPI Challenge 2017. 4TU.ResearchData.
https://doi.org/10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b
Loan applications at a Dutch financial institution, Jan 2016 - Feb 2017.

Usage: python src/ingest_bpic2017.py path/to/BPI_Challenge_2017.xes.gz
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd
import pm4py

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "bpic2017_events.parquet"
EXPECTED_SHA256 = "183c5e5189282779c811c78c33ff936351b3dd201165d612211fc220936f8249"

KEEP = {
    "case:concept:name": "case_id",
    "concept:name": "activity",
    "lifecycle:transition": "lifecycle",
    "time:timestamp": "timestamp",
    "org:resource": "resource",
    "EventOrigin": "event_origin",
    "EventID": "event_id",
    "OfferID": "offer_id",
    "case:LoanGoal": "loan_goal",
    "case:ApplicationType": "application_type",
    "case:RequestedAmount": "requested_amount",
    "CreditScore": "credit_score",
    "OfferedAmount": "offered_amount",
    "Accepted": "accepted",
    "Selected": "selected",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(path):
    digest = sha256(path)
    print(f"SHA-256 {digest}" + ("  (matches)" if digest == EXPECTED_SHA256 else "  (DIFFERENT FILE)"))
    df = pm4py.read_xes(str(path))
    df = df[[c for c in KEEP if c in df.columns]].rename(columns=KEEP)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("Europe/Amsterdam")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"{len(df):,} events, {df['case_id'].nunique():,} cases -> {OUT}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

"""Build case- and work-item-level tables from the real BPIC 2017 log.

BPIC 2017 has three event families:
  A_  application state changes   O_  offer state changes
  W_  work items with lifecycle (schedule / start / suspend / resume / complete / ate_abort / withdraw)

Duration is split into bank-side time (queue waits, active work) and
customer-side time (returning a signed offer, resubmitting missing documents),
because a long case is not necessarily slow *bank* work.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "bpic2017_events.parquet"
OUT = ROOT / "data" / "processed"
TERMINAL = ["A_Pending", "A_Denied", "A_Cancelled"]  # funded / denied / cancelled
H = 3600.0
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def load():
    df = pd.read_parquet(RAW)
    df["activity"] = df["activity"].str.strip()
    # Stable order within identical timestamps keeps the logged sequence.
    df = df.reset_index().rename(columns={"index": "seq"})
    return df.sort_values(["case_id", "timestamp", "seq"]).reset_index(drop=True)


def workitems(df):
    """One row per W_ work-item instance: queue wait and active (hands-on) time."""
    w = df[df["event_origin"] == "Workflow"][["case_id", "activity", "lifecycle", "timestamp", "resource"]].copy()
    w["t"] = (w["timestamp"] - EPOCH).dt.total_seconds()  # float seconds, avoids tz object math
    rows = []
    for (case, act), g in w.groupby(["case_id", "activity"], sort=False):
        sched = None; started = None; active = 0.0; first_start = None; res = None
        for lc, ts, r in zip(g["lifecycle"].to_numpy(), g["t"].to_numpy(), g["resource"].to_numpy()):
            if lc == "schedule":
                if sched is not None or first_start is not None:  # previous instance never closed
                    rows.append((case, act, sched, first_start, active / H, "open", res))
                sched, started, active, first_start, res = ts, None, 0.0, None, None
            elif lc in ("start", "resume"):
                started = ts
                if first_start is None:
                    first_start, res = ts, r
            elif lc in ("suspend", "complete", "ate_abort", "withdraw"):
                if started is not None:
                    active += ts - started
                    started = None
                if lc != "suspend":
                    rows.append((case, act, sched, first_start, active / H, lc, res))
                    sched, active, first_start, res = None, 0.0, None, None
        if sched is not None or first_start is not None:
            rows.append((case, act, sched, first_start, active / H, "open", res))
    wi = pd.DataFrame(rows, columns=["case_id", "activity", "scheduled", "first_start",
                                     "active_hours", "end_state", "resource"])
    for c in ("scheduled", "first_start"):
        wi[c] = pd.to_datetime(wi[c], unit="s", utc=True).dt.tz_convert("Europe/Amsterdam")
    wi["queue_hours"] = (wi["first_start"] - wi["scheduled"]).dt.total_seconds() / H
    return wi


def first_ts(df, acts):
    m = df["activity"].isin(acts) if isinstance(acts, (list, set, tuple)) else df["activity"] == acts
    return df[m].groupby("case_id")["timestamp"].min()


def resubmission_waits(df):
    """Customer time from each A_Incomplete to the next A_Validating."""
    a = df[df["activity"].isin(["A_Incomplete", "A_Validating"])][["case_id", "activity", "timestamp"]]
    nxt = a.groupby("case_id")["timestamp"].shift(-1)
    nxt_act = a.groupby("case_id")["activity"].shift(-1)
    m = (a["activity"] == "A_Incomplete") & (nxt_act == "A_Validating")
    return ((nxt[m] - a.loc[m, "timestamp"]).dt.total_seconds() / H).groupby(a.loc[m, "case_id"]).sum()


def build(df):
    g = df.groupby("case_id")
    cases = g.agg(created=("timestamp", "min"), loan_goal=("loan_goal", "first"),
                  application_type=("application_type", "first"),
                  requested_amount=("requested_amount", "first"))
    term = df[df["activity"].isin(TERMINAL)].groupby("case_id").first()
    cases["outcome"] = term["activity"].map(
        {"A_Pending": "Funded", "A_Denied": "Denied", "A_Cancelled": "Cancelled"})
    cases["outcome"] = cases["outcome"].fillna("Ongoing")
    cases["ended"] = term["timestamp"]
    cases["duration_days"] = (cases["ended"] - cases["created"]).dt.total_seconds() / 86400

    acts = df[df["event_origin"] != "Workflow"]
    counts = acts.groupby(["case_id", "activity"]).size().unstack(fill_value=0)
    cases["n_offers"] = counts.get("O_Create Offer", 0)
    cases["n_incomplete"] = counts.get("A_Incomplete", 0)
    cases["n_validating"] = counts.get("A_Validating", 0)
    cases["rework"] = cases["n_incomplete"] > 0
    cases["submitted_online"] = counts.get("A_Submitted", 0) > 0
    cases["fraud_check"] = df[df["activity"] == "W_Assess potential fraud"].groupby("case_id").size() \
        .reindex(cases.index).fillna(0) > 0
    cases["credit_score"] = df.groupby("case_id")["credit_score"].max()

    sent = first_ts(df, ["O_Sent (mail and online)", "O_Sent (online only)"])
    returned = first_ts(df, "O_Returned")
    cases["prep_to_offer_hours"] = (sent - cases["created"]).dt.total_seconds() / H
    cases["offer_return_wait_hours"] = (returned - sent).dt.total_seconds() / H
    cases["resubmission_wait_hours"] = resubmission_waits(df).reindex(cases.index).fillna(0.0)

    wi = workitems(df)
    wsum = wi.groupby("case_id").agg(bank_active_hours=("active_hours", "sum"),
                                     bank_queue_hours=("queue_hours", "sum"))
    vq = wi[wi["activity"] == "W_Validate application"].groupby("case_id")["queue_hours"].sum()
    cases = cases.join(wsum)
    cases["validation_queue_hours"] = vq.reindex(cases.index).fillna(0.0)

    # Work in progress at creation: cases created earlier and not yet ended.
    created = np.sort(cases["created"].to_numpy())
    ended = np.sort(cases["ended"].dropna().to_numpy())
    c = cases["created"].to_numpy()
    cases["wip_at_create"] = np.searchsorted(created, c, side="left") - np.searchsorted(ended, c, side="right")
    cases["created_month"] = cases["created"].dt.strftime("%Y-%m")
    return cases.reset_index(), wi


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    cases, wi = build(df)
    cases.to_parquet(OUT / "bpic_cases.parquet", index=False)
    wi.to_parquet(OUT / "bpic_workitems.parquet", index=False)
    print(f"{len(cases):,} cases, {len(wi):,} work items")
    print(cases["outcome"].value_counts().to_string())


if __name__ == "__main__":
    main()

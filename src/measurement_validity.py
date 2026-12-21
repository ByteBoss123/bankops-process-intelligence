"""Measurement validity: do the numbers measure what we claim they measure?

Part A - process metrics on BPIC 2017
  1. Is 'offer returned' a customer timestamp? Test how often O_Returned is logged
     within 60 s of an employee picking up validation work.
  2. Is case duration a valid proxy for bank effort? Spearman correlation with
     hands-on work time.

Part B - survey psychometrics (for the survey half of mixed-methods work)
  Reliability of the 5 Big Five scales in the public SAPA 'bfi' survey
  (Revelle, psych R package; 2,800 respondents, 25 IPIP items, 6-point scale):
  Cronbach's alpha, item-rest correlations, and what happens when reverse-keyed
  items are not reversed. Demographic columns are dropped and not analysed.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
BFI_SHA256 = "68ae71a96c2157b0c49b8d8f8ccaee1292f5e92adce9a3f202fdc7efac883dc9"
SCALES = {"Agreeableness": "A", "Conscientiousness": "C", "Extraversion": "E", "Neuroticism": "N", "Openness": "O"}
REVERSED = {"A1", "C4", "C5", "E1", "E2", "O2", "O5"}  # per the psych package documentation


def o_returned_pickup_share():
    e = pd.read_parquet(RAW / "bpic2017_events.parquet", columns=["case_id", "activity", "timestamp"])
    e["activity"] = e["activity"].str.strip()
    r = e[e["activity"] == "O_Returned"].reset_index()
    v = e[e["activity"] == "A_Validating"][["case_id", "timestamp"]].rename(columns={"timestamp": "tv"})
    m = r.merge(v, on="case_id")
    m["gap"] = (m["timestamp"] - m["tv"]).dt.total_seconds().abs()
    return float((m.groupby("index")["gap"].min() <= 60).reindex(r["index"]).fillna(False).mean()), int(len(r))


def cronbach_alpha(items):
    items = items.dropna()
    k = items.shape[1]
    return float(k / (k - 1) * (1 - items.var(ddof=1).sum() / items.sum(axis=1).var(ddof=1))), int(len(items))


def item_rest(items):
    items = items.dropna()
    return {c: round(float(np.corrcoef(items[c], items.drop(columns=c).sum(axis=1))[0, 1]), 3) for c in items}


def psychometrics():
    path = RAW / "bfi.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == BFI_SHA256, "bfi.csv differs from the verified download"
    df = pd.read_csv(path).drop(columns=["rownames", "gender", "education", "age"])
    keyed = df.copy()
    for c in REVERSED:
        keyed[c] = 7 - keyed[c]
    rows = []
    for name, p in SCALES.items():
        cols = [f"{p}{i}" for i in range(1, 6)]
        a, n = cronbach_alpha(keyed[cols])
        a_wrong, _ = cronbach_alpha(df[cols])
        ir = item_rest(keyed[cols])
        rows.append({"scale": name, "n_complete": n, "alpha": round(a, 3),
                     "alpha_if_reverse_keying_skipped": round(a_wrong, 3),
                     "weakest_item": min(ir, key=ir.get), "weakest_item_rest_r": min(ir.values()),
                     "reverse_items": ",".join(sorted(c for c in cols if c in REVERSED)) or "-"})
    return pd.DataFrame(rows)


def main():
    share, n_ret = o_returned_pickup_share()
    cases = pd.read_parquet(PROC / "bpic_cases.parquet")
    f = cases[cases["outcome"] == "Funded"]
    rho, p = stats.spearmanr(f["duration_days"], f["bank_active_hours"])
    psy = psychometrics()
    psy.to_csv(PROC / "psychometrics_bfi.csv", index=False)
    out = {
        "o_returned_events": n_ret,
        "o_returned_logged_at_pickup_share": round(share, 4),
        "spearman_duration_vs_hands_on_work": round(float(rho), 3),
        "spearman_p": float(p),
        "funded_cases": int(len(f)),
        "bfi_reliability": psy.to_dict(orient="records"),
    }
    (PROC / "measurement_validity.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

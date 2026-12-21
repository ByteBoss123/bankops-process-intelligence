"""Write flat CSV extracts for the Tableau dashboard (see reports/tableau_dashboard_spec.md)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "data" / "tableau"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c = pd.read_parquet(PROC / "bpic_cases.parquet")
    c["other_hours"] = (c["duration_days"] * 24 - c[["prep_to_offer_hours", "offer_return_wait_hours",
                                                     "resubmission_wait_hours"]].fillna(0).sum(axis=1)).clip(lower=0)
    for col in ("created", "ended"):
        c[col] = c[col].dt.tz_localize(None)
    cols = ["case_id", "created", "ended", "created_month", "outcome", "duration_days", "loan_goal",
            "application_type", "requested_amount", "n_offers", "n_incomplete", "rework", "submitted_online",
            "prep_to_offer_hours", "offer_return_wait_hours", "resubmission_wait_hours", "other_hours",
            "bank_active_hours", "bank_queue_hours", "wip_at_create"]
    c[cols].to_csv(OUT / "cases.csv", index=False)

    phases = c[c["outcome"] == "Funded"].melt(
        id_vars=["case_id", "created_month", "loan_goal", "rework"],
        value_vars=["prep_to_offer_hours", "offer_return_wait_hours", "resubmission_wait_hours", "other_hours"],
        var_name="phase", value_name="hours")
    phases.to_csv(OUT / "funded_phase_hours_long.csv", index=False)

    for name in ("bpic_variants.csv", "queue_by_load_decile.csv", "did_event_study.csv",
                 "simulation_results.csv", "regression_coefficients.csv", "bpic_time_decomposition_funded.csv"):
        pd.read_csv(PROC / name).to_csv(OUT / name, index=False)
    print(f"Tableau extracts -> {OUT}")
    for p in sorted(OUT.glob("*.csv")):
        print(f"  {p.name}: {sum(1 for _ in open(p)) - 1:,} rows")


if __name__ == "__main__":
    main()

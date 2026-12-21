"""Regression with assumption checks, and a test of three competing explanations
for slow funded applications:

  H1 customer completeness  - incomplete files force extra validation rounds
  H2 bank capacity          - more work in progress -> longer queues
  H3 product / case mix     - some loan types are just slower

Model: OLS on log(duration days) for funded cases, HC3 robust standard errors.
"""
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from statsmodels.stats.diagnostic import het_breuschpagan  # noqa: E402
from statsmodels.stats.outliers_influence import variance_inflation_factor  # noqa: E402
from statsmodels.stats.stattools import jarque_bera  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"

GROUPS = {
    "H1 customer completeness": "C(incomplete_cat, Treatment('0'))",
    "H2 bank capacity": "wip_100",
    "H3 product mix": "C(goal) + C(application_type) + log_amount + multi_offer",
}
OTHER = "submitted_online + fraud_check + C(created_month)"


def prepare(cases):
    f = cases[(cases["outcome"] == "Funded")
              & cases["created_month"].between("2016-02", "2016-11")].copy()
    # Jan 2016 excluded: the log starts empty, so work in progress is understated.
    # Dec 2016 onward excluded: slow cases may not have finished before the log ends.
    f = f[f["duration_days"] > 0]
    f["log_duration"] = np.log(f["duration_days"])
    f["incomplete_cat"] = f["n_incomplete"].clip(upper=2).astype(int).astype(str).replace({"2": "2+"})
    top = f["loan_goal"].value_counts().index[:6]
    f["goal"] = f["loan_goal"].where(f["loan_goal"].isin(top), "Other")
    f["log_amount"] = np.log1p(f["requested_amount"])
    f["multi_offer"] = (f["n_offers"] > 1).astype(int)
    f["wip_100"] = f["wip_at_create"] / 100
    f["submitted_online"] = f["submitted_online"].astype(int)
    f["fraud_check"] = f["fraud_check"].astype(int)
    return f


def formula(drop=None):
    terms = [t for k, t in GROUPS.items() if k != drop] + [OTHER]
    return "log_duration ~ " + " + ".join(terms)


def pct(b):
    return 100 * (np.exp(b) - 1)


def queue_vs_load(f):
    """H2 tested on a purely bank-side queue: W_Complete application waits
    (scheduled -> first picked up) against open cases at the time of scheduling."""
    cases = pd.read_parquet(PROC / "bpic_cases.parquet")
    wi = pd.read_parquet(PROC / "bpic_workitems.parquet")
    q = wi[(wi["activity"] == "W_Complete application") & wi["queue_hours"].notna()].copy()
    q = q[q["scheduled"].dt.strftime("%Y-%m").between("2016-02", "2016-11")]
    created = np.sort(cases["created"].to_numpy())
    ended = np.sort(cases["ended"].dropna().to_numpy())
    t = q["scheduled"].to_numpy()
    q["wip"] = np.searchsorted(created, t) - np.searchsorted(ended, t, side="right")
    q["wip_decile"] = pd.qcut(q["wip"], 10, labels=False) + 1
    q["dow"] = q["scheduled"].dt.dayofweek
    q["hour"] = q["scheduled"].dt.hour
    q["month"] = q["scheduled"].dt.strftime("%Y-%m")
    q["log_q"] = np.log1p(q["queue_hours"])
    m = smf.ols("log_q ~ I(wip/100) + C(dow) + C(hour) + C(month)", data=q).fit(cov_type="HC3")
    by_dec = q.groupby("wip_decile").agg(wip_mid=("wip", "median"), median_queue_hours=("queue_hours", "median"),
                                         p75_queue_hours=("queue_hours", lambda s: s.quantile(0.75)),
                                         items=("queue_hours", "size")).round(2)
    by_dec.to_csv(PROC / "queue_by_load_decile.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(by_dec["wip_mid"], by_dec["median_queue_hours"], marker="o", label="median")
    ax.plot(by_dec["wip_mid"], by_dec["p75_queue_hours"], marker="s", label="75th percentile")
    ax.set(xlabel="Open applications when work item was scheduled", ylabel="Hours until picked up",
           title="W_Complete application queue vs load")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "queue_vs_load.png", dpi=120)
    plt.close(fig)
    return {
        "work_items": int(len(q)),
        "pct_change_in_(1+queue_hours)_per_100_open_cases": round(pct(m.params["I(wip / 100)"]), 2),
        "p": float(m.pvalues["I(wip / 100)"]),
        "controls": "day of week, hour of day, month fixed effects",
    }


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    f = prepare(pd.read_parquet(PROC / "bpic_cases.parquet"))
    full = smf.ols(formula(), data=f).fit(cov_type="HC3")
    naive = smf.ols("log_duration ~ C(incomplete_cat, Treatment('0'))", data=f).fit(cov_type="HC3")

    # Drop-one contribution of each hypothesis group to explained variance
    contrib = {k: round(full.rsquared - smf.ols(formula(k), data=f).fit().rsquared, 4) for k in GROUPS}

    # Assumption checks
    resid, fitted = full.resid, full.fittedvalues
    bp_stat, bp_p, _, _ = het_breuschpagan(resid, full.model.exog)
    jb_stat, jb_p, skew, kurt = jarque_bera(resid)
    num = f[["wip_100", "log_amount", "multi_offer", "submitted_online", "fraud_check"]].assign(const=1.0)
    vif = {c: round(variance_inflation_factor(num.values, i), 2) for i, c in enumerate(num.columns) if c != "const"}

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(fitted, resid, s=2, alpha=0.2)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set(xlabel="Fitted log(duration)", ylabel="Residual", title="Residuals vs fitted")
    q = np.sort((resid - resid.mean()) / resid.std())
    th = np.sort(np.random.default_rng(0).standard_normal(len(q)))
    ax[1].scatter(th, q, s=2, alpha=0.3)
    ax[1].plot([-4, 4], [-4, 4], color="k", lw=0.8)
    ax[1].set(xlabel="Normal quantiles", ylabel="Standardised residuals", title="Q-Q plot")
    fig.tight_layout()
    fig.savefig(FIG / "regression_diagnostics.png", dpi=120)
    plt.close(fig)

    keys = [k for k in full.params.index if not k.startswith("C(created_month")]
    coefs = pd.DataFrame({"coef": full.params[keys], "se_hc3": full.bse[keys], "p": full.pvalues[keys],
                          "pct_effect": pct(full.params[keys])})
    ci = full.conf_int().loc[keys]
    coefs["pct_ci_low"], coefs["pct_ci_high"] = pct(ci[0]), pct(ci[1])
    coefs.round(5).to_csv(PROC / "regression_coefficients.csv")

    k1 = "C(incomplete_cat, Treatment('0'))[T.1]"
    k2 = "C(incomplete_cat, Treatment('0'))[T.2+]"
    summary = {
        "sample": "funded cases created Feb-Nov 2016",
        "n": int(full.nobs), "r2": round(full.rsquared, 4), "adj_r2": round(full.rsquared_adj, 4),
        "one_incomplete_round_pct_effect": {
            "naive": round(pct(naive.params[k1]), 1), "adjusted": round(pct(full.params[k1]), 1),
            "adjusted_95ci": [round(pct(full.conf_int().loc[k1, 0]), 1), round(pct(full.conf_int().loc[k1, 1]), 1)]},
        "two_plus_incomplete_rounds_pct_effect": round(pct(full.params[k2]), 1),
        "wip_per_100_open_cases_pct_effect": round(pct(full.params["wip_100"]), 2),
        "wip_95ci": [round(pct(full.conf_int().loc["wip_100", 0]), 2), round(pct(full.conf_int().loc["wip_100", 1]), 2)],
        "wip_p": float(full.pvalues["wip_100"]),
        "r2_lost_when_group_dropped": contrib,
        "diagnostics": {
            "breusch_pagan_p": float(bp_p),
            "jarque_bera_p": float(jb_p), "residual_skew": round(float(skew), 3),
            "residual_kurtosis": round(float(kurt), 3), "vif_numeric": vif,
        },
    }
    # Robustness: median (quantile) regression is insensitive to the heavy tails
    med = smf.quantreg(formula(), data=f).fit(q=0.5)
    summary["median_regression_robustness"] = {
        "one_incomplete_round_pct_effect": round(pct(med.params[k1]), 1),
        "two_plus_rounds_pct_effect": round(pct(med.params[k2]), 1),
        "wip_per_100_pct_effect": round(pct(med.params["wip_100"]), 2),
        "wip_p": float(med.pvalues["wip_100"]),
    }
    summary["capacity_direct_check"] = queue_vs_load(f)
    (PROC / "regression_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(coefs.round(4).to_string())


if __name__ == "__main__":
    main()

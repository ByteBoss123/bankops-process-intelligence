"""Evaluating operational changes on real BPIC 2017 data.

1. Natural experiment: in June 2016 monthly applications jumped ~45% (2,066 in
   May -> 3,003 in June) and stayed high. BPIC 2017 documents no policy change,
   so this is a load shock, not a designed intervention.
   Difference-in-differences: did the shock slow cases that need extra
   validation rounds (incomplete files) MORE than cases that do not?
   Groups: rework vs no rework. Periods: Feb-May (pre) vs Jul-Oct (post); June
   is the transition month and is excluded.

2. Experiment design for the intervention the analysis points to (an intake
   completeness checklist): A/B test power calculation using the real variance.
"""
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from statsmodels.stats.power import NormalIndPower, TTestIndPower  # noqa: E402
from statsmodels.stats.proportion import proportion_effectsize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
PRE, POST = ("2016-02", "2016-05"), ("2016-07", "2016-10")
CONTROLS = "C(goal) + log_amount + multi_offer + submitted_online"


def prepare():
    c = pd.read_parquet(PROC / "bpic_cases.parquet")
    f = c[(c["outcome"] == "Funded") & (c["duration_days"] > 0)].copy()
    f["log_duration"] = np.log(f["duration_days"])
    top = f["loan_goal"].value_counts().index[:6]
    f["goal"] = f["loan_goal"].where(f["loan_goal"].isin(top), "Other")
    f["log_amount"] = np.log1p(f["requested_amount"])
    f["multi_offer"] = (f["n_offers"] > 1).astype(int)
    f["submitted_online"] = f["submitted_online"].astype(int)
    f["treated"] = f["rework"].astype(int)
    f["week"] = f["created"].dt.strftime("%G-%V")
    return c, f


def did(f):
    d = f[f["created_month"].between(*PRE) | f["created_month"].between(*POST)].copy()
    d["post"] = d["created_month"].between(*POST).astype(int)
    m = smf.ols(f"log_duration ~ treated * post + {CONTROLS}", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["week"])[0]})
    b, lo, hi = m.params["treated:post"], *m.conf_int().loc["treated:post"]
    cell = d.groupby(["post", "treated"])["duration_days"].median().round(2)
    share = d.groupby("post")["treated"].mean()
    return {
        "n": int(m.nobs),
        "median_days": {"pre_no_rework": cell[(0, 0)], "pre_rework": cell[(0, 1)],
                        "post_no_rework": cell[(1, 0)], "post_rework": cell[(1, 1)]},
        "did_pct_effect": round(100 * (np.exp(b) - 1), 2),
        "did_95ci": [round(100 * (np.exp(lo) - 1), 2), round(100 * (np.exp(hi) - 1), 2)],
        "did_p": float(m.pvalues["treated:post"]),
        "post_pct_effect_on_no_rework_cases": round(100 * (np.exp(m.params["post"]) - 1), 2),
        "rework_share_pre_post": [round(float(share[0]), 3), round(float(share[1]), 3)],
        "se": "clustered by creation week",
    }


def event_study(f):
    d = f[f["created_month"].between("2016-02", "2016-11")].copy()
    months = sorted(d["created_month"].unique())
    base = "2016-05"
    for mth in months:
        if mth != base:
            d[f"t_{mth.replace('-', '_')}"] = ((d["created_month"] == mth) & (d["treated"] == 1)).astype(int)
    terms = " + ".join(c for c in d.columns if c.startswith("t_2016"))
    m = smf.ols(f"log_duration ~ treated + C(created_month) + {terms} + {CONTROLS}", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["week"])[0]})
    rows = [{"month": base, "coef": 0.0, "lo": 0.0, "hi": 0.0}]
    for mth in months:
        if mth == base:
            continue
        k = f"t_{mth.replace('-', '_')}"
        lo, hi = m.conf_int().loc[k]
        rows.append({"month": mth, "coef": m.params[k], "lo": lo, "hi": hi})
    es = pd.DataFrame(rows).sort_values("month")
    es[["coef", "lo", "hi"]] = 100 * (np.exp(es[["coef", "lo", "hi"]]) - 1)
    pre = [k for k in m.params.index if k.startswith("t_2016_0") and k < "t_2016_05"]
    joint = m.f_test(" = ".join(pre) + " = 0") if len(pre) > 1 else None
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(es["month"], es["coef"], yerr=[es["coef"] - es["lo"], es["hi"] - es["coef"]], fmt="o", capsize=3)
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline("2016-06", color="r", ls="--", lw=0.8)
    ax.set(ylabel="Rework vs no-rework gap, % (relative to May)", title="Event study: load shock in June 2016")
    plt.xticks(rotation=45)
    fig.tight_layout()
    fig.savefig(FIG / "did_event_study.png", dpi=120)
    plt.close(fig)
    es.round(2).to_csv(PROC / "did_event_study.csv", index=False)
    return {"pre_trend_joint_f_p": float(joint.pvalue) if joint is not None else None,
            "months": es.round(2).to_dict(orient="records")}


def power(c, f):
    """A/B test of an intake completeness checklist, randomised per application."""
    base_rate = float(c.loc[c["created_month"].between("2016-02", "2016-11"), "rework"].mean())
    sd = float(f.loc[f["created_month"].between("2016-02", "2016-11"), "log_duration"].std())
    monthly = float(c[c["created_month"].between("2016-02", "2016-11")].groupby("created_month").size().mean())
    out = {"baseline_rework_rate": round(base_rate, 4), "sd_log_duration_funded": round(sd, 4),
           "applications_per_month": round(monthly)}
    rows = []
    for drop_pp in (2, 5, 10):
        es = proportion_effectsize(base_rate, base_rate - drop_pp / 100)
        n = NormalIndPower().solve_power(es, alpha=0.05, power=0.8, alternative="two-sided")
        rows.append({"outcome": "rework rate", "detectable_effect": f"-{drop_pp} pp",
                     "n_per_arm": int(np.ceil(n)), "weeks_needed": round(2 * n / (monthly / 4.345), 1)})
    for pct_red in (3, 5, 10):
        es = -np.log(1 - pct_red / 100) / sd
        n = TTestIndPower().solve_power(es, alpha=0.05, power=0.8)
        n_apps = n / 0.55  # ~55% of applications end funded, so duration is observed for those only
        rows.append({"outcome": "funded-case duration", "detectable_effect": f"-{pct_red}%",
                     "n_per_arm": int(np.ceil(n_apps)), "weeks_needed": round(2 * n_apps / (monthly / 4.345), 1)})
    out["sample_sizes"] = rows
    return out


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    c, f = prepare()
    res = {"load_shock_did": did(f), "event_study": event_study(f), "ab_test_design": power(c, f)}
    (PROC / "intervention_summary.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()

"""SimPy queueing model of the validation team, parameterised from real BPIC 2017 work items.

Real inputs (Feb-Nov 2016, weekdays):
  * arrivals    - validation jobs per working hour (W_Validate application pick-ups)
  * service     - empirical hands-on time per validation job (resampled, heavy-tailed)
  * extra passes caused by incomplete files (A_Validating count beyond one per case)

Not observable in the log: how many people are dedicated to validation (the log
shows who touched a job, not their other duties), and the true arrival time of
returned paperwork. Staffing is therefore swept as a parameter, and the model is
used to show the SHAPE of the response, not to predict actual waits.
"""
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import simpy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "bpic2017_events.parquet"
PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
WORK_HOURS_PER_DAY = 9  # 08:00-17:00 carries ~90% of real pick-ups


def inputs():
    wi = pd.read_parquet(PROC / "bpic_workitems.parquet")
    v = wi[(wi["activity"] == "W_Validate application") & wi["first_start"].notna()]
    v = v[v["first_start"].dt.strftime("%Y-%m").between("2016-02", "2016-11")
          & (v["first_start"].dt.dayofweek < 5)]
    days = v["first_start"].dt.date.nunique()
    lam = len(v) / days / WORK_HOURS_PER_DAY
    service = v["active_hours"].to_numpy()
    service = service[service > 0]
    ev = pd.read_parquet(RAW, columns=["case_id", "activity"])
    val = ev[ev["activity"].str.strip() == "A_Validating"].groupby("case_id").size()
    extra_share = float((val.sum() - len(val)) / val.sum())
    return {"arrivals_per_work_hour": lam, "service_hours": service, "weekdays": days,
            "validation_jobs": int(len(v)), "share_of_validations_that_are_repeat_passes": extra_share,
            "validators_seen_per_day_median": float(v.groupby(v["first_start"].dt.date)["resource"].nunique().median())}


def simulate(lam, service, servers, hours=6000.0, warmup=300.0, seed=0, exponential_mean=None):
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    team = simpy.Resource(env, capacity=servers)
    waits = []

    def job(arrival):
        with team.request() as req:
            yield req
            if arrival >= warmup:
                waits.append(env.now - arrival)
            yield env.timeout(rng.exponential(exponential_mean) if exponential_mean else rng.choice(service))

    def source():
        while True:
            yield env.timeout(rng.exponential(1 / lam))
            env.process(job(env.now))

    env.process(source())
    env.run(until=hours)
    return float(np.mean(waits)), float(np.percentile(waits, 90))


def erlang_c_wait(lam, mean_s, cv2, c):
    """Allen-Cunneen approximation for M/G/c mean queue wait (used to check the simulator)."""
    a = lam * mean_s
    rho = a / c
    if rho >= 1:
        return math.inf
    s = sum(a ** k / math.factorial(k) for k in range(c))
    pc = (a ** c / math.factorial(c)) / ((1 - rho) * s + a ** c / math.factorial(c))
    return pc / (c / mean_s - lam) * (1 + cv2) / 2


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    inp = inputs()
    lam, svc = inp["arrivals_per_work_hour"], inp["service_hours"]
    mean_s, cv2 = float(svc.mean()), float(svc.var() / svc.mean() ** 2)
    offered = lam * mean_s  # server-hours of work arriving per working hour

    rows = []
    for c in (4, 5, 6, 8):
        for mult in (0.6, 0.8, 1.0, 1.1, 1.2):
            for scenario, cut in (("as is", 0.0), ("50% fewer incomplete files", 0.5)):
                lam_s = lam * mult * (1 - cut * inp["share_of_validations_that_are_repeat_passes"])
                rho = lam_s * mean_s / c
                if rho >= 0.98:
                    continue
                w, p90 = simulate(lam_s, svc, c, seed=c * 100 + int(mult * 10))
                rows.append({"validators": c, "load_multiplier": mult, "scenario": scenario,
                             "utilisation": round(rho, 3), "mean_wait_hours": round(w, 3),
                             "p90_wait_hours": round(p90, 3),
                             "allen_cunneen_wait_hours": round(erlang_c_wait(lam_s, mean_s, cv2, c), 3)})
    res = pd.DataFrame(rows)
    res.to_csv(PROC / "simulation_results.csv", index=False)

    base = res[res["scenario"] == "as is"]
    rel_err = (base["mean_wait_hours"] - base["allen_cunneen_wait_hours"]).abs() / base["allen_cunneen_wait_hours"]
    # Exact check: with exponential service the model is M/M/c, whose mean wait is
    # known in closed form (Erlang C). The simulator must reproduce it.
    exact = []
    for c, mult in ((4, 0.8), (5, 1.0), (5, 1.1), (6, 1.2)):
        sim_w = np.mean([simulate(lam * mult, svc, c, hours=20000, seed=k, exponential_mean=mean_s)[0] for k in range(3)])
        th = erlang_c_wait(lam * mult, mean_s, 1.0, c)
        exact.append({"validators": c, "utilisation": round(lam * mult * mean_s / c, 3),
                      "simulated": round(float(sim_w), 4), "erlang_c": round(th, 4),
                      "rel_error": round(abs(sim_w - th) / th, 3)})
    piv = res.pivot_table(index=["validators", "load_multiplier"], columns="scenario", values="mean_wait_hours")
    piv["reduction_pct"] = 100 * (1 - piv["50% fewer incomplete files"] / piv["as is"])
    piv = piv.reset_index().merge(base[["validators", "load_multiplier", "utilisation"]])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for c, g in base.groupby("validators"):
        ax.plot(g["utilisation"], g["mean_wait_hours"], marker="o", label=f"{c} validators")
    ax.set(xlabel="Utilisation of validation team", ylabel="Mean wait before pick-up (working hours)",
           title="Simulated validation queue: waits grow non-linearly with load")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "simulation_wait_vs_utilisation.png", dpi=120)
    plt.close(fig)

    summary = {
        "inputs": {"arrivals_per_work_hour": round(lam, 2), "mean_service_hours": round(mean_s, 3),
                   "service_cv": round(math.sqrt(cv2), 2),
                   "offered_load_server_hours_per_hour": round(offered, 2),
                   "share_of_validations_that_are_repeat_passes": round(inp["share_of_validations_that_are_repeat_passes"], 4),
                   "validators_seen_per_day_median": inp["validators_seen_per_day_median"],
                   "weekdays": inp["weekdays"], "validation_jobs": inp["validation_jobs"]},
        "simulator_check_mm_c_vs_exact_erlang_c": exact,
        "heavy_tailed_vs_allen_cunneen_median_rel_error": round(float(rel_err.median()), 3),
        "intervention_effect_by_utilisation": piv[piv["as is"] >= 0.05].sort_values("utilisation")[
            ["validators", "load_multiplier", "utilisation", "as is", "50% fewer incomplete files", "reduction_pct"]
        ].round(3).to_dict(orient="records"),
    }
    (PROC / "simulation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

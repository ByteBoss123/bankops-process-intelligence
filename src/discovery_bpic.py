"""Process discovery, variants, conformance and time decomposition on real BPIC 2017.

Control flow is analysed on the application (A_) lifecycle, the level a
process owner reasons about; W_ work items feed the time decomposition.
"""
import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
import pandas as pd  # noqa: E402
import pm4py  # noqa: E402
from pm4py.objects.process_tree.utils.generic import parse as parse_tree  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "bpic2017_events.parquet"
PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"

# Normative application lifecycle: one validation pass, one decision.
REFERENCE_MODEL = (
    "->( 'A_Create Application', X( tau, 'A_Submitted' ), 'A_Concept', 'A_Accepted', 'A_Complete', "
    "X( 'A_Cancelled', ->( 'A_Validating', X( 'A_Pending', 'A_Denied', 'A_Cancelled' ) ) ) )"
)
PHASES = {
    "prep_to_offer_hours": "Application to first offer sent (bank + applicant call)",
    "offer_return_wait_hours": "Offer sent to offer logged as returned (customer + intake pick-up)",
    "resubmission_wait_hours": "Incomplete files to next validation (customer + pick-up)",
    "other_hours": "Remaining time (validation passes to final decision)",
}


def a_log():
    df = pd.read_parquet(RAW, columns=["case_id", "activity", "timestamp", "event_origin"])
    df["activity"] = df["activity"].str.strip()
    df = df.reset_index().sort_values(["case_id", "timestamp", "index"])
    a = df[df["event_origin"] == "Application"][["case_id", "activity", "timestamp"]]
    return pm4py.format_dataframe(a, case_id="case_id", activity_key="activity", timestamp_key="timestamp")


def variants(a, cases):
    v = a.groupby("case:concept:name")["concept:name"].agg(" > ".join).rename("variant")
    t = cases.set_index("case_id").join(v)
    out = t.groupby("variant").agg(cases=("outcome", "size"), outcome=("outcome", lambda s: s.mode()[0]),
                                   median_duration_days=("duration_days", "median")) \
        .sort_values("cases", ascending=False)
    out["share"] = out["cases"] / out["cases"].sum()
    out["cumulative_share"] = out["share"].cumsum()
    out.insert(0, "rank", range(1, len(out) + 1))
    return out.reset_index()


def conformance(a, closed_ids):
    log = a[a["case:concept:name"].isin(closed_ids)]
    net, im, fm = pm4py.convert_to_petri_net(parse_tree(REFERENCE_MODEL))
    pm4py.save_vis_petri_net(net, im, fm, str(FIG / "bpic_reference_model.png"))
    tbr = pm4py.fitness_token_based_replay(log, net, im, fm)
    aligns = pm4py.conformance_diagnostics_alignments(log, net, im, fm)
    ids = log["case:concept:name"].drop_duplicates().tolist()
    fit = pd.Series([x["fitness"] for x in aligns], index=ids)
    dev = Counter()
    for x in aligns:
        for lm, mm in x["alignment"]:
            if mm == ">>" and lm != ">>":
                dev[f"unexpected {lm}"] += 1
            elif lm == ">>" and mm not in (None, ">>"):
                dev[f"skipped {mm}"] += 1
    return fit, {
        "cases_checked": len(ids),
        "token_replay_log_fitness": round(tbr["log_fitness"], 4),
        "pct_traces_fully_fitting": round(tbr["percentage_of_fitting_traces"], 2),
        "alignment_mean_fitness": round(float(fit.mean()), 4),
        "deviation_moves": dict(dev.most_common(8)),
    }


def decomposition(cases):
    f = cases[cases["outcome"] == "Funded"].copy()
    f = f.dropna(subset=["prep_to_offer_hours", "offer_return_wait_hours"])
    f["total_hours"] = f["duration_days"] * 24
    f["other_hours"] = f["total_hours"] - f[["prep_to_offer_hours", "offer_return_wait_hours",
                                              "resubmission_wait_hours"]].sum(axis=1)
    rows = []
    for col, label in PHASES.items():
        rows.append({"phase": label, "column": col, "median_hours": f[col].median(),
                     "mean_hours": f[col].mean(),
                     "share_of_total_time": f[col].sum() / f["total_hours"].sum()})
    rows.append({"phase": "Hands-on bank work (W_ start->suspend/complete)", "column": "bank_active_hours",
                 "median_hours": f["bank_active_hours"].median(), "mean_hours": f["bank_active_hours"].mean(),
                 "share_of_total_time": f["bank_active_hours"].sum() / f["total_hours"].sum()})
    return pd.DataFrame(rows), int(len(f)), float((f["other_hours"] < -0.01).mean())


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    cases = pd.read_parquet(PROC / "bpic_cases.parquet")
    a = a_log()

    net, im, fm = pm4py.discover_petri_net_inductive(a, noise_threshold=0.2)
    pm4py.save_vis_petri_net(net, im, fm, str(FIG / "bpic_discovered_petri_net.png"))
    fitness = pm4py.fitness_token_based_replay(a, net, im, fm)["log_fitness"]
    precision = pm4py.precision_token_based_replay(a, net, im, fm)
    dfg, sa, ea = pm4py.discover_dfg(a)
    pm4py.save_vis_dfg(dfg, sa, ea, str(FIG / "bpic_process_map_frequency.png"))
    perf, sa2, ea2 = pm4py.discover_performance_dfg(a)
    pm4py.save_vis_performance_dfg(perf, sa2, ea2, str(FIG / "bpic_process_map_performance.png"),
                                   aggregation_measure="median")

    var = variants(a, cases)
    closed = cases.loc[cases["outcome"] != "Ongoing", "case_id"]
    fit, conf = conformance(a, set(closed))
    rework = cases.set_index("case_id")["rework"].reindex(fit.index)
    conf["non_fitting_cases"] = int((fit < 0.999999).sum())
    conf["non_fitting_that_have_incomplete_files"] = int(((fit < 0.999999) & rework).sum())
    dec, n_funded, neg_other = decomposition(cases)

    var.to_csv(PROC / "bpic_variants.csv", index=False)
    dec.to_csv(PROC / "bpic_time_decomposition_funded.csv", index=False)
    summary = {
        "cases": int(len(cases)),
        "outcomes": cases["outcome"].value_counts().to_dict(),
        "application_level_variants": int(len(var)),
        "top5_variant_coverage": round(float(var["cumulative_share"].iloc[4]), 4),
        "rework_rate_any_incomplete_files": round(float(cases["rework"].mean()), 4),
        "discovered_model": {"miner": "inductive, noise 0.2", "fitness": round(fitness, 4),
                             "precision": round(float(precision), 4)},
        "conformance_vs_reference": conf,
        "funded_cases_in_decomposition": n_funded,
        "decomposition_rows_with_negative_remainder": round(neg_other, 4),
        "median_duration_days": cases.groupby("outcome")["duration_days"].median().round(2).to_dict(),
    }
    (PROC / "bpic_discovery_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(var.head(8)[["rank", "cases", "share", "outcome", "median_duration_days", "variant"]].round(3).to_string(index=False))
    print(dec.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

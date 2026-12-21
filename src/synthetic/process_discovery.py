"""Day 2 - process discovery, variants, bottlenecks and conformance with PM4Py.

Outputs go to data/processed/ (tables) and reports/figures/ (process maps).
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pm4py
from pm4py.objects.process_tree.utils.generic import parse as parse_tree
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "synthetic" / "banking_event_log.csv"
OUT = ROOT / "data" / "synthetic"
FIG = ROOT / "reports" / "figures" / "synthetic"

# Normative ("to-be") process: one verification pass, optional manual review,
# exactly one decision. Rework loops are deviations from this model.
REFERENCE_MODEL = (
    "->( 'Application Received', 'Document Verification', 'Risk Assessment', "
    "X( tau, 'Manual Review' ), X( 'Approval', 'Rejection' ) )"
)


def load():
    df = pd.read_csv(RAW, parse_dates=["start_timestamp", "timestamp"])
    df = df.sort_values(["case_id", "timestamp"]).reset_index(drop=True)
    return pm4py.format_dataframe(df, case_id="case_id", activity_key="activity",
                                  timestamp_key="timestamp", start_timestamp_key="start_timestamp")


def case_table(df):
    g = df.groupby("case:concept:name")
    cases = pd.DataFrame({
        "start": g["start_timestamp"].min(),
        "end": g["time:timestamp"].max(),
        "application_type": g["application_type"].first(),
        "outcome": g["outcome"].first(),
        "variant": g["concept:name"].agg(" -> ".join),
        "n_events": g.size(),
        "verifications": g["concept:name"].agg(lambda s: (s == "Document Verification").sum()),
        "manual_review": g["concept:name"].agg(lambda s: (s == "Manual Review").any()),
    })
    cases["duration_min"] = (cases["end"] - cases["start"]).dt.total_seconds() / 60
    cases["rework"] = cases["verifications"] > 1
    return cases


def variant_table(cases):
    v = cases.groupby("variant").agg(
        cases=("duration_min", "size"),
        median_duration_min=("duration_min", "median"),
        mean_duration_min=("duration_min", "mean"),
        p90_duration_min=("duration_min", lambda s: s.quantile(0.9)),
    ).sort_values("cases", ascending=False)
    v["share_of_cases"] = v["cases"] / v["cases"].sum()
    v["cumulative_share"] = v["share_of_cases"].cumsum()
    v.insert(0, "variant_rank", range(1, len(v) + 1))
    return v.reset_index()


def activity_table(df):
    d = df.copy()
    d["prev_end"] = d.groupby("case:concept:name")["time:timestamp"].shift()
    d["service_min"] = (d["time:timestamp"] - d["start_timestamp"]).dt.total_seconds() / 60
    d["wait_before_min"] = (d["start_timestamp"] - d["prev_end"]).dt.total_seconds() / 60
    a = d.groupby("concept:name").agg(
        events=("service_min", "size"),
        median_service_min=("service_min", "median"),
        median_wait_before_min=("wait_before_min", "median"),
        p90_wait_before_min=("wait_before_min", lambda s: s.quantile(0.9)),
        total_service_min=("service_min", "sum"),
        total_wait_before_min=("wait_before_min", "sum"),
    )
    a["total_time_min"] = a["total_service_min"] + a["total_wait_before_min"].fillna(0)
    a["share_of_all_case_time"] = a["total_time_min"] / a["total_time_min"].sum()
    return a.sort_values("total_time_min", ascending=False).reset_index().rename(
        columns={"concept:name": "activity"})


def handoff_table(df):
    edges = []
    for _, g in df.groupby("case:concept:name"):
        acts = g["concept:name"].tolist()
        ends = g["time:timestamp"].tolist()
        starts = g["start_timestamp"].tolist()
        for i in range(len(acts) - 1):
            edges.append((acts[i], acts[i + 1], (starts[i + 1] - ends[i]).total_seconds() / 60))
    e = pd.DataFrame(edges, columns=["source", "target", "wait_min"])
    counts = Counter(zip(e["source"], e["target"]))
    h = e.groupby(["source", "target"])["wait_min"].agg(["median", "mean"]).reset_index()
    h["frequency"] = [counts[(s, t)] for s, t in zip(h["source"], h["target"])]
    h = h.rename(columns={"median": "median_wait_min", "mean": "mean_wait_min"})
    return h[["source", "target", "frequency", "median_wait_min", "mean_wait_min"]].sort_values(
        "frequency", ascending=False)


def bootstrap_median_diff(a, b, n=5000, seed=7):
    rng = np.random.default_rng(seed)
    diffs = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(n)]
    return np.percentile(diffs, [2.5, 97.5])


def compare(cases, flag):
    a = cases.loc[cases[flag], "duration_min"].to_numpy()
    b = cases.loc[~cases[flag], "duration_min"].to_numpy()
    lo, hi = bootstrap_median_diff(a, b)
    return {
        "group": flag, "n_with": int(len(a)), "n_without": int(len(b)),
        "median_with_min": round(float(np.median(a)), 1),
        "median_without_min": round(float(np.median(b)), 1),
        "median_diff_min": round(float(np.median(a) - np.median(b)), 1),
        "median_diff_95ci": [round(float(lo), 1), round(float(hi), 1)],
        "mann_whitney_p": float(stats.mannwhitneyu(a, b).pvalue),
    }


def conformance(df, cases):
    log = df[["case:concept:name", "concept:name", "time:timestamp"]]
    FIG.mkdir(parents=True, exist_ok=True)
    tree = parse_tree(REFERENCE_MODEL)
    net, im, fm = pm4py.convert_to_petri_net(tree)
    pm4py.save_vis_petri_net(net, im, fm, str(FIG / "reference_model_petri_net.png"))
    tbr = pm4py.fitness_token_based_replay(log, net, im, fm)
    aligns = pm4py.conformance_diagnostics_alignments(log, net, im, fm)
    case_ids = log["case:concept:name"].drop_duplicates().tolist()  # pm4py keeps log order
    per_case = pd.DataFrame({
        "case_id": case_ids,
        "alignment_fitness": [a["fitness"] for a in aligns],
        "alignment_cost": [a["cost"] for a in aligns],
    }).set_index("case_id")
    per_case["conforms"] = per_case["alignment_fitness"] >= 0.999999
    # Which moves break conformance? Log-only moves = activities the model did not expect.
    dev = Counter()
    for a in aligns:
        for log_move, model_move in a["alignment"]:
            if model_move == ">>" and log_move != ">>":
                dev[f"unexpected '{log_move}'"] += 1
            elif log_move == ">>" and model_move not in (None, ">>"):
                dev[f"skipped '{model_move}'"] += 1
    per_case = per_case.join(cases[["rework", "variant"]])
    summary = {
        "token_replay_log_fitness": round(tbr["log_fitness"], 4),
        "token_replay_pct_fitting_traces": round(tbr["percentage_of_fitting_traces"], 2),
        "alignment_avg_fitness": round(float(per_case["alignment_fitness"].mean()), 4),
        "conforming_cases": int(per_case["conforms"].sum()),
        "non_conforming_cases": int((~per_case["conforms"]).sum()),
        "non_conforming_that_are_rework": int((~per_case["conforms"] & per_case["rework"]).sum()),
        "deviation_moves": dict(dev.most_common()),
    }
    return per_case.reset_index(), summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df = load()
    cases = case_table(df)

    # 1. Process discovery
    dfg, sa, ea = pm4py.discover_dfg(df)
    pm4py.save_vis_dfg(dfg, sa, ea, str(FIG / "process_map_frequency.png"))
    perf, sa_p, ea_p = pm4py.discover_performance_dfg(df)
    pm4py.save_vis_performance_dfg(perf, sa_p, ea_p, str(FIG / "process_map_performance.png"))
    net, im, fm = pm4py.discover_petri_net_inductive(df, noise_threshold=0.0)
    pm4py.save_vis_petri_net(net, im, fm, str(FIG / "discovered_petri_net.png"))
    discovered_fitness = pm4py.fitness_token_based_replay(df, net, im, fm)
    discovered_precision = pm4py.precision_token_based_replay(df, net, im, fm)

    # 2-4. Variants, activities (bottlenecks), hand-offs
    variants = variant_table(cases)
    activities = activity_table(df)
    handoffs = handoff_table(df)

    # 5. Conformance against the reference model
    conf_cases, conf_summary = conformance(df, cases)

    # 6. Association tests (descriptive; mechanisms are planted by the generator)
    tests = [compare(cases, "rework"), compare(cases, "manual_review")]
    by_type = cases.groupby("application_type").agg(
        cases=("rework", "size"), rework_rate=("rework", "mean"),
        manual_review_rate=("manual_review", "mean"),
        median_duration_min=("duration_min", "median")).reset_index()

    cases.reset_index().to_csv(OUT / "cases.csv", index=False)
    variants.to_csv(OUT / "variants.csv", index=False)
    activities.to_csv(OUT / "activity_stats.csv", index=False)
    handoffs.to_csv(OUT / "handoffs_directly_follows.csv", index=False)
    conf_cases.to_csv(OUT / "conformance_per_case.csv", index=False)
    by_type.to_csv(OUT / "by_application_type.csv", index=False)

    summary = {
        "cases": int(len(cases)), "events": int(len(df)),
        "distinct_variants": int(len(variants)),
        "top3_variant_coverage": round(float(variants["cumulative_share"].iloc[2]), 4),
        "median_case_duration_min": round(float(cases["duration_min"].median()), 1),
        "mean_case_duration_min": round(float(cases["duration_min"].mean()), 1),
        "rework_rate": round(float(cases["rework"].mean()), 4),
        "manual_review_rate": round(float(cases["manual_review"].mean()), 4),
        "approval_rate": round(float((cases["outcome"] == "Approval").mean()), 4),
        "discovered_model_fitness": round(discovered_fitness["log_fitness"], 4),
        "discovered_model_precision": round(float(discovered_precision), 4),
        "top_activity_by_total_time": activities.iloc[0]["activity"],
        "top_activity_share_of_time": round(float(activities.iloc[0]["share_of_all_case_time"]), 4),
        # Document Verification's waiting time mixes internal queueing with the
        # customer resubmitting documents; split out the resubmission hand-off.
        "resubmission_wait_share_of_case_time": round(float(
            handoffs.query("source == 'Request Missing Documents' and target == 'Document Verification'")
            .eval("frequency * mean_wait_min").sum() / cases["duration_min"].sum()), 4),
        "conformance": conf_summary,
        "duration_comparisons": tests,
    }
    (OUT / "day2_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    print("\nTop variants:\n", variants[["variant_rank", "cases", "share_of_cases",
                                         "median_duration_min", "variant"]].head(8).to_string(index=False))
    print("\nActivities by total time:\n", activities.round(1).to_string(index=False))
    print("\nBy application type:\n", by_type.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

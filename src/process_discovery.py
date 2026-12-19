"""Day 2 - Process discovery, variants, bottlenecks and conformance (PM4Py).

Outputs go to data/processed/ and reports/. Waiting time = time from the
previous event's completion to this event's start (queue time); processing
time = start to completion of the same event.
"""
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pm4py
from pm4py.objects.process_tree.utils.generic import parse as parse_tree

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "banking_event_log.csv"
PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"

# Policy (normative) model, written by hand from the process description,
# NOT discovered from the data, so conformance is measured against intent.
POLICY_TREE = (
    "->( 'Application Received', "
    "*( 'Document Verification', 'Request Missing Documents' ), "
    "'Risk Assessment', "
    "X( tau, 'Manual Review' ), "
    "X( 'Approval', 'Rejection' ) )"
)


def load_log() -> pd.DataFrame:
    df = pd.read_csv(RAW, parse_dates=["start_timestamp", "timestamp"])
    df = df.sort_values(["case_id", "timestamp"]).reset_index(drop=True)
    df = pm4py.format_dataframe(df, case_id="case_id", activity_key="activity",
                                timestamp_key="timestamp", start_timestamp_key="start_timestamp")
    prev_end = df.groupby("case_id")["timestamp"].shift(1)
    df["wait_min"] = (df["start_timestamp"] - prev_end).dt.total_seconds() / 60
    df["proc_min"] = (df["timestamp"] - df["start_timestamp"]).dt.total_seconds() / 60
    return df


def case_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("case_id")
    cases = pd.DataFrame({
        "start": g["start_timestamp"].min(),
        "end": g["timestamp"].max(),
        "variant": g["activity"].agg(lambda s: " > ".join(s)),
        "n_events": g.size(),
        "application_type": g["application_type"].first(),
        "outcome": g["outcome"].first(),
        "rework_count": g["rework_count"].first(),
        "manual_review": g["activity"].agg(lambda s: "Manual Review" in set(s)),
        "total_wait_min": g["wait_min"].sum(),
        "total_proc_min": g["proc_min"].sum(),
    })
    cases["cycle_time_hr"] = (cases["end"] - cases["start"]).dt.total_seconds() / 3600
    return cases


def variant_table(cases: pd.DataFrame) -> pd.DataFrame:
    v = cases.groupby("variant").agg(
        cases=("cycle_time_hr", "size"),
        median_cycle_hr=("cycle_time_hr", "median"),
        mean_cycle_hr=("cycle_time_hr", "mean"),
        approval_rate=("outcome", lambda s: (s == "Approved").mean()),
    ).sort_values("cases", ascending=False)
    v["share"] = v["cases"] / v["cases"].sum()
    v["cum_share"] = v["share"].cumsum()
    return v.reset_index()


def transition_table(df: pd.DataFrame) -> pd.DataFrame:
    """Directly-follows edges with frequency and the queue wait before the target."""
    nxt = df.groupby("case_id")["activity"].shift(-1)
    nxt_wait = df.groupby("case_id")["wait_min"].shift(-1)
    edges = list(zip(df["activity"], nxt))
    counts = Counter((a, b) for a, b in edges if isinstance(b, str))
    t = pd.DataFrame([(a, b, n) for (a, b), n in counts.items()],
                     columns=["source", "target", "frequency"])
    w = pd.DataFrame({"source": df["activity"], "target": nxt, "wait": nxt_wait}).dropna()
    agg = w.groupby(["source", "target"])["wait"].agg(
        mean_wait_min="mean", median_wait_min="median", total_wait_hr=lambda s: s.sum() / 60)
    t = t.merge(agg.reset_index(), on=["source", "target"])
    t["share_of_all_waiting"] = t["total_wait_hr"] / t["total_wait_hr"].sum()
    return t.sort_values("total_wait_hr", ascending=False).reset_index(drop=True)


def activity_table(df: pd.DataFrame) -> pd.DataFrame:
    a = df.groupby("activity").agg(
        events=("activity", "size"),
        cases=("case_id", "nunique"),
        mean_wait_min=("wait_min", "mean"),
        median_wait_min=("wait_min", "median"),
        mean_proc_min=("proc_min", "mean"),
        total_wait_hr=("wait_min", lambda s: s.sum() / 60),
        total_proc_hr=("proc_min", lambda s: s.sum() / 60),
    )
    a["share_of_all_waiting"] = a["total_wait_hr"] / a["total_wait_hr"].sum()
    return a.sort_values("total_wait_hr", ascending=False).reset_index()


def conformance(log) -> tuple[pd.DataFrame, dict]:
    tree = parse_tree(POLICY_TREE)
    net, im, fm = pm4py.convert_to_petri_net(tree)
    pm4py.save_vis_petri_net(net, im, fm, str(FIG / "policy_model_petri_net.png"))
    diag = pm4py.conformance_diagnostics_alignments(log, net, im, fm)
    case_ids = [t.attributes["concept:name"] for t in log]
    rows = []
    for cid, d in zip(case_ids, diag):
        moves = [m for m in d["alignment"] if m[0] != m[1]]
        log_only = [m[0] for m in moves if m[1] == ">>"]
        model_only = [m[1] for m in moves if m[0] == ">>" and m[1] is not None]
        rows.append({"case_id": cid, "fitness": d["fitness"], "cost": d["cost"],
                     "extra_in_log": "; ".join(log_only),
                     "missing_from_log": "; ".join(model_only)})
    c = pd.DataFrame(rows)
    c["fits"] = (c["extra_in_log"] == "") & (c["missing_from_log"] == "")
    fit = pm4py.fitness_alignments(log, net, im, fm)
    prec = pm4py.precision_alignments(log, net, im, fm)
    summary = {
        "policy_model": POLICY_TREE,
        "cases": int(len(c)),
        "fully_conforming_cases": int(c["fits"].sum()),
        "deviating_cases": int((~c["fits"]).sum()),
        "pct_fitting_traces": float(fit.get("percFitTraces", float("nan"))),
        "avg_trace_fitness": float(fit.get("averageFitness", float("nan"))),
        "log_fitness": float(fit.get("log_fitness", float("nan"))),
        "precision": float(prec),
        "deviation_types": c.loc[~c["fits"], "missing_from_log"].replace("", "(extra events only)")
                             .value_counts().to_dict(),
    }
    return c, summary


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df = load_log()
    log = pm4py.convert_to_event_log(df)

    cases = case_table(df)
    variants = variant_table(cases)
    trans = transition_table(df)
    acts = activity_table(df)
    res = (df.groupby(["activity", "resource"])["proc_min"]
             .agg(events="size", mean_proc_min="mean", median_proc_min="median").reset_index())

    # Process maps
    dfg, sa, ea = pm4py.discover_dfg(df)
    pm4py.save_vis_dfg(dfg, sa, ea, str(FIG / "dfg_frequency.png"))
    perf_dfg, sa2, ea2 = pm4py.discover_performance_dfg(df)
    pm4py.save_vis_performance_dfg(perf_dfg, sa2, ea2, str(FIG / "dfg_performance.png"))
    net, im, fm = pm4py.discover_petri_net_inductive(df, noise_threshold=0.2)
    pm4py.save_vis_petri_net(net, im, fm, str(FIG / "discovered_petri_net_im_0.2.png"))

    conf_cases, conf = conformance(log)

    cases.to_csv(PROC / "cases.csv")
    variants.to_csv(PROC / "variants.csv", index=False)
    trans.to_csv(PROC / "transitions.csv", index=False)
    acts.to_csv(PROC / "activity_stats.csv", index=False)
    res.to_csv(PROC / "resource_stats.csv", index=False)
    conf_cases.to_csv(PROC / "conformance_cases.csv", index=False)

    summary = {
        "cases": int(len(cases)),
        "events": int(len(df)),
        "variants": int(len(variants)),
        "top3_variant_coverage": float(variants["share"].head(3).sum()),
        "variants_for_80pct_coverage": int((variants["cum_share"] < 0.8).sum() + 1),
        "median_cycle_hr": float(cases["cycle_time_hr"].median()),
        "mean_cycle_hr": float(cases["cycle_time_hr"].mean()),
        "p90_cycle_hr": float(cases["cycle_time_hr"].quantile(0.9)),
        "share_of_cycle_time_waiting": float(cases["total_wait_min"].sum() /
                                             (cases["cycle_time_hr"].sum() * 60)),
        "rework_case_share": float((cases["rework_count"] > 0).mean()),
        "manual_review_share": float(cases["manual_review"].mean()),
        "top_bottleneck_edge": trans.iloc[0][["source", "target", "frequency", "mean_wait_min",
                                              "share_of_all_waiting"]].to_dict(),
        "conformance": conf,
    }
    (PROC / "day2_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()

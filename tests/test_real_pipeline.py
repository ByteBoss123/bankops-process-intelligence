import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from build_cases import resubmission_waits, workitems  # noqa: E402
from measurement_validity import cronbach_alpha  # noqa: E402
from rag_assistant import PEOPLE_RE, grounding_check  # noqa: E402
from simulate_validation import erlang_c_wait, simulate  # noqa: E402

RAW = ROOT / "data" / "raw" / "bpic2017_events.parquet"
PROC = ROOT / "data" / "processed"
needs_data = pytest.mark.skipif(not RAW.exists(), reason="BPIC 2017 not downloaded")
T0 = pd.Timestamp("2016-03-01 09:00", tz="Europe/Amsterdam")


def ev(rows):
    return pd.DataFrame([{"case_id": "C1", "activity": a, "lifecycle": lc, "timestamp": T0 + pd.Timedelta(hours=h),
                          "resource": "User_1", "event_origin": "Workflow" if a.startswith("W_") else "Application"}
                         for a, lc, h in rows])


def test_workitem_queue_and_active_time():
    df = ev([("W_Validate application", "schedule", 0), ("W_Validate application", "start", 1),
             ("W_Validate application", "suspend", 1.5), ("W_Validate application", "resume", 3),
             ("W_Validate application", "complete", 3.25)])
    wi = workitems(df)
    assert len(wi) == 1
    assert wi["queue_hours"].iloc[0] == pytest.approx(1.0)
    assert wi["active_hours"].iloc[0] == pytest.approx(0.75)


def test_resubmission_wait_sums_each_round():
    df = ev([("A_Validating", "complete", 0), ("A_Incomplete", "complete", 1), ("A_Validating", "complete", 6),
             ("A_Incomplete", "complete", 7), ("A_Validating", "complete", 9)])
    assert resubmission_waits(df)["C1"] == pytest.approx(5 + 2)


def test_grounding_accepts_rounding_but_catches_changes():
    docs = [{"id": "time_split", "text": "Hands-on work is 0.24% of elapsed time, median 186.9 h."}]
    assert grounding_check("Work is 0.2% of time, median 187 h. [time_split]", docs)["grounded"]
    assert not grounding_check("Median is 236.0 h. [time_split]", docs)["grounded"]
    assert not grounding_check("Work is 0.24% of time. [regression]", docs)["grounded"]


def test_people_guard_targets_individuals_only():
    assert PEOPLE_RE.search("Which employee is slowest?")
    assert PEOPLE_RE.search("Is User_17 underperforming?")
    assert not PEOPLE_RE.search("Is the team understaffed?")
    assert not PEOPLE_RE.search("How long does validation take?")


def test_simulator_matches_exact_mmc():
    lam, mean_s, c = 10.0, 0.25, 3  # utilisation 0.83
    sim = np.mean([simulate(lam, None, c, hours=20000, seed=s, exponential_mean=mean_s)[0] for s in range(3)])
    assert sim == pytest.approx(erlang_c_wait(lam, mean_s, 1.0, c), rel=0.08)


def test_cronbach_alpha_known_values():
    rng = np.random.default_rng(0)
    base = rng.normal(size=500)
    identical = pd.DataFrame({f"i{k}": base for k in range(4)})
    assert cronbach_alpha(identical)[0] == pytest.approx(1.0)
    noise = pd.DataFrame(rng.normal(size=(5000, 4)))
    assert abs(cronbach_alpha(noise)[0]) < 0.1


@needs_data
def test_real_log_passes_validation():
    from validate_bpic import validate
    df = pd.read_parquet(RAW)
    df["activity"] = df["activity"].str.strip()
    checks, _ = validate(df)
    assert all(checks.values()), checks


@needs_data
def test_sql_and_pandas_agree():
    from sql_layer import cross_check, run
    assert all(cross_check(*run()).values())


@needs_data
def test_headline_numbers_are_internally_consistent():
    d = json.loads((PROC / "bpic_discovery_summary.json").read_text())
    assert sum(d["outcomes"].values()) == d["cases"] == 31509
    dec = pd.read_csv(PROC / "bpic_time_decomposition_funded.csv")
    four_phases = dec[dec["column"] != "bank_active_hours"]["share_of_total_time"].sum()
    assert four_phases == pytest.approx(1.0, abs=1e-6)

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "synthetic"))
from generate_data import generate  # noqa: E402
from process_discovery import activity_table, case_table, conformance  # noqa: E402
from validate_data import validate  # noqa: E402
import pm4py  # noqa: E402


@pytest.fixture(scope="module")
def raw():
    return generate(n_cases=300, seed=1)


@pytest.fixture(scope="module")
def log(raw):
    df = raw.sort_values(["case_id", "timestamp"]).reset_index(drop=True)
    return pm4py.format_dataframe(df, case_id="case_id", activity_key="activity",
                                  timestamp_key="timestamp", start_timestamp_key="start_timestamp")


def test_generator_is_deterministic():
    pd.testing.assert_frame_equal(generate(50, seed=3), generate(50, seed=3))


def test_generated_log_passes_validation(raw):
    assert all(validate(raw).values())


def test_validator_catches_broken_log(raw):
    bad = raw.copy()
    bad.loc[0, "start_timestamp"] = bad.loc[0, "timestamp"] + pd.Timedelta(minutes=5)
    bad = bad.drop(index=bad[bad["activity"].isin(["Approval", "Rejection"])].index[:1])
    results = validate(bad)
    assert not results["start <= complete for every event"]
    assert not results["every case ends in Approval or Rejection"]


def test_activity_time_adds_up_to_case_time(log):
    cases = case_table(log)
    acts = activity_table(log)
    assert acts["total_time_min"].sum() == pytest.approx(cases["duration_min"].sum(), rel=1e-9)


def test_nonconforming_cases_are_exactly_rework_cases(log):
    cases = case_table(log)
    per_case, _ = conformance(log, cases)
    assert ((~per_case["conforms"]) == per_case["rework"]).all()

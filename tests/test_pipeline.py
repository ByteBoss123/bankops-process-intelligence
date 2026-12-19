"""Checks that the pipeline recovers the ground truth injected by generate_data.py."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generate_data import build_log  # noqa: E402
from validate_data import validate  # noqa: E402

PROC = ROOT / "data" / "processed"


@pytest.fixture(scope="module")
def log():
    return build_log()


def test_generator_is_deterministic(log):
    pd.testing.assert_frame_equal(log, build_log())


def test_validation_passes(log):
    assert all(validate(log).values())


def test_validation_catches_bad_order(log):
    bad = log.copy()
    bad.loc[0, "start_timestamp"] = bad.loc[0, "timestamp"] + pd.Timedelta(hours=1)
    assert not validate(bad)["start_before_complete"]


def test_conformance_flags_exactly_the_injected_deviations(log):
    conf = pd.read_csv(PROC / "conformance_cases.csv")
    flagged = set(conf.loc[conf["missing_from_log"].notna(), "case_id"])
    acts = log.groupby("case_id")["activity"].agg(set)
    injected = {c for c, a in acts.items()
                if "Document Verification" not in a or "Risk Assessment" not in a}
    assert flagged == injected


def test_rework_edge_is_top_waiting_bottleneck():
    t = pd.read_csv(PROC / "transitions.csv")
    assert (t.iloc[0]["source"], t.iloc[0]["target"]) == ("Request Missing Documents", "Document Verification")


def test_variant_counts_sum_to_cases():
    v = pd.read_csv(PROC / "variants.csv")
    assert v["cases"].sum() == 1000

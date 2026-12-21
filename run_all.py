"""Run the full pipeline in order. Stops at the first failing step."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
STEPS = [
    ["src/download_data.py"],
    ["src/ingest_bpic2017.py", str(RAW / "BPI_Challenge_2017.xes.gz")],
    ["src/validate_bpic.py"],
    ["src/build_cases.py"],
    ["src/discovery_bpic.py"],
    ["src/regression_bpic.py"],
    ["src/intervention_bpic.py"],
    ["src/simulate_validation.py"],
    ["src/sql_layer.py"],
    ["src/measurement_validity.py"],
    ["src/eval_rag.py"],
    ["src/tableau_extracts.py"],
]

if __name__ == "__main__":
    env = {**os.environ, "TQDM_DISABLE": "1", "MPLBACKEND": "Agg"}
    skip_ingest = (RAW / "bpic2017_events.parquet").exists() and "--reingest" not in sys.argv
    for step in STEPS:
        if skip_ingest and step[0] in ("src/download_data.py", "src/ingest_bpic2017.py"):
            continue
        print(f"\n=== {step[0]} ===", flush=True)
        r = subprocess.run([sys.executable, *step], cwd=ROOT, env=env)
        if r.returncode:
            sys.exit(f"Step failed: {step[0]}")
    print("\nAll steps completed.")

#!/usr/bin/env python
"""Exercise offline strategy search and EA replay using only the synthetic fixture."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run_script(script, arguments, directory, env):
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / script), *arguments],
        cwd=directory, env=env, capture_output=True, text=True, timeout=180,
    )
    if result.returncode:
        raise RuntimeError(f"{script} failed:\n{result.stdout}\n{result.stderr}")
    return result


def main():
    with tempfile.TemporaryDirectory(prefix="orderplace-smoke-") as directory:
        work = Path(directory)
        env = dict(os.environ)
        env.update({
            "ORDERPLACE_DATA_ROOT": str(ROOT / "examples" / "toy_data"),
            "ORDERPLACE_CACHE_DIR": str(work / "cache"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "42",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MPLBACKEND": "Agg",
        })
        print("[1/3] Checking the synthetic fixture and core dependencies...", flush=True)
        run_script("scripts/check_environment.py", ["--dataset", "adaptec1", "--provider", "mock"], work, env)
        print("[2/3] Searching with nine built-ins and one offline mock proposal...", flush=True)
        result = run_script("run_evolution.py", [
            "--provider", "mock", "--dataset", "adaptec1", "--base_seed", "42",
            "--n_workers", "1", "--n_samples", "2", "--n_generations", "1",
            "--n_new_per_gen", "1", "--top_k_evolve", "2", "--skip_ea",
            "--save_dir", str(work / "search"), "--stats_dir", str(work / "stats"),
        ], work, env)
        population = json.loads((work / "search" / "population_adaptec1_seed42.json").read_text())
        custom = [item for item in population["individuals"] if item["name"] == "mock_strategy_1"]
        assert len(population["individuals"]) == 10, result.stdout
        assert len(custom) == 1 and custom[0]["valid_ratio"] == 1.0, result.stdout
        assert math.isfinite(custom[0]["min_hpwl"]), result.stdout
        assert (work / "cache" / "initial_layouts_adaptec1_n2_seed42.pkl").is_file()
        print("[3/3] Replaying the saved custom strategy through short EA refinement...", flush=True)
        result = run_script("run_strategy_from_population.py", [
            "--dataset", "adaptec1", "--search_dir", str(work / "search"),
            "--strategy", "mock_strategy_1", "--seed", "42",
            "--init_round", "2", "--stop_round", "3", "--save_dir", str(work / "replay"), "--quiet",
        ], work, env)
        placement = work / "replay" / "placement" / "adaptec1_seed_42_mock_strategy_1.csv"
        assert placement.is_file(), result.stdout
        rows = list(csv.reader(placement.open()))
        assert {row[0] for row in rows if len(row) == 3} == {"o1", "o2", "o3", "o4"}, rows
        curve = work / "replay" / "curve" / "adaptec1_seed_42_mock_strategy_1.csv"
        evaluations = list(csv.reader(curve.open()))
        assert len(evaluations) == 5 and all(math.isfinite(float(row[0])) for row in evaluations)
    print("PASS: offline search, population serialization, cache creation and custom EA replay.")
    print("Synthetic fixture only; no network calls, real benchmarks or persistent experiment outputs.")


if __name__ == "__main__":
    main()

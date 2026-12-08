"""Run the outer PPO experiment with shared archived short-run warm starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import learned_order_search as base
import placement_order_ea as engine
from weight_cnn_ppo_search import WARM, best, order_for, ppo_search

RESULTS = Path("result")
ARCHIVES = {
    4: RESULTS / "weight_cnn_ppo_adaptec2_20261202",
    8: RESULTS / "weight_cnn_ppo_8_adaptec2_20261202",
}
SEEDS = {4: (951, 952, 953), 8: (913, 914, 915)}
OUTPUT = RESULTS / "weight_order_ppo_adaptec2_20261203"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=int, choices=ARCHIVES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", choices=("netlist", "scalars"), required=True)
    parser.add_argument("--torch-python", type=Path, required=True)
    args = parser.parse_args()
    if args.seed not in SEEDS[args.weights]:
        parser.error("--seed must match the archived run for --weights")
    archive = ARCHIVES[args.weights] / f"seed{args.seed}"
    config = json.loads((archive / "config.json").read_text())
    assert config["dataset"] == "adaptec2" and config["orientations"] == 4
    assert config["initializations"] == 100 and config["inner_ea"] == 100
    root = OUTPUT / f"weights{args.weights}" / f"seed{args.seed}" / args.mode
    root.mkdir(parents=True, exist_ok=True)
    kernel = Path(config["kernel"])
    inner_seed = config["inner_seed"]
    common = [dict(row, image=None) for row in base.read_rows(archive / "shared" / "scores.json")]
    assert len(common) == WARM and all(len(row["weights"]) == args.weights for row in common)
    _, features = base.prepare("adaptec2", kernel, 4, True)
    archived_log = archive.with_suffix(".log").read_text(encoding="utf-8")
    readiness = next(line.split() for line in archived_log.splitlines() if line.startswith("CPU_READY "))
    assert (engine.grid, engine.step) == tuple(map(int, readiness[2:4])) and features[1].sum() > 0
    assert all(order_for(row["weights"], features) == row["order"] for row in common)
    settings = dict(dataset="adaptec2", grid=engine.grid, orientations=4, seed=args.seed,
                    weight_count=args.weights, inner_seed=inner_seed, long_seed=inner_seed,
                    milestones=[512, 1024], mode=args.mode, warm_archive=str(archive),
                    features=["weights", "short_lp_mhpwl"] + (
                        ["netlist_front", "netlist_back", "netlist_cross", "netlist_rank_span"]
                        if args.mode == "netlist" else []),
                    reward="fixed warm median relative MHPWL", workers=4)
    config_path = root / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != settings:
        raise RuntimeError("Existing experiment configuration differs")
    base.write_json(config_path, settings)
    print("READY", settings, flush=True)
    with ProcessPoolExecutor(settings["workers"], mp_context=mp.get_context("fork")) as pool:
        # Establish workers before the policy subprocess imports its CPU runtime.
        archived = next(row for row in common if row["score"] is not None)
        replay = pool.submit(base.short_evaluation, (archived["order"], inner_seed)).result()
        assert (replay["before_lp"], replay["score"]) == (archived["before_lp"], archived["score"])
        print("WARM_MATCH", replay["before_lp"], replay["score"], flush=True)
        for budget in settings["milestones"]:
            options = SimpleNamespace(output=root, budget=budget, seed=args.seed,
                                      inner_seed=inner_seed, weight_count=args.weights,
                                      torch_python=args.torch_python)
            rows = ppo_search(options, pool, common, features, False, observation_mode=args.mode)
            path = root / f"short_{budget}.json"
            base.write_json(path, rows[:budget])
            print("SHORT_COMPLETE", budget, best(rows[:budget]), flush=True)
        for budget in settings["milestones"]:
            long = root / f"long_{budget}"
            base.validate(pool, long, rows[:budget], "adaptec2", inner_seed, kernel)
            finalists = json.loads((long / "finalists.json").read_text())
            if not all(row["legal"] and row["converged"] for row in finalists):
                raise RuntimeError(f"At least one finalist did not reach a legal converged result in {long}")
    base.write_json(root / "complete.json", {"status": "complete", "milestones": settings["milestones"]})


if __name__ == "__main__":
    main()


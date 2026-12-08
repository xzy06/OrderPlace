"""Evaluate a cloned policy in closed-loop replay and optionally fine-tune it."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import multiprocessing as mp
from pathlib import Path
import pickle
from shutil import copy2
import subprocess
from types import SimpleNamespace

import numpy as np

import learned_order_search as base
import run_local_replay_ppo as local
from run_single_decode_ppo import Layout, atomic_pickle, digest

EXPERT = Path("result/supervised_replay_order_adaptec2_20261204")
OUTPUT = Path("result/replay_bc_then_ppo_adaptec2_20261204")
TORCH = "/data0/cjy_cxsj/miniconda3/envs/cvpr/bin/python"
SEEDS = (2026, 2027, 2028)
FIRST_BUDGET = 4096


def make_bank(seed):
    with np.load(EXPERT / "dataset.npz") as archive:
        test = set(archive["layout_key"][archive["split"] == 2])
    distinct = {}
    for source_seed in SEEDS:
        for layout in local.starting_layouts(source_seed):
            key = digest(layout.xy, layout.angles).hex()
            if key in test:
                distinct.setdefault(key, layout)
    assert set(distinct) == test and len(test) >= local.LANES * 2
    bank = sorted(distinct.values(), key=lambda layout: layout.score)
    order = np.random.default_rng(seed).permutation(len(bank) - 1) + 1
    return [bank[0], *(bank[i] for i in order)]


def state_for(bank):
    return dict(lanes=[dict(layout=x, attempt=0, stagnant=0, restarts=0) for x in bank[:local.LANES]],
                stats=dict(evaluations=0, legal=0, accepted=0, global_improvements=0,
                           restarts=0, changed_order=0),
                best=bank[0], history=[bank[0].score], updates=0, seconds=0.)


def gate(output):
    rows = []
    for seed in SEEDS:
        root = output / f"seed{seed}"
        a = base.read_rows(root / "keep/result.json")
        b = base.read_rows(root / "frozen/result.json")
        assert a["evaluations"] == b["evaluations"] == FIRST_BUDGET
        rows.append(dict(seed=seed, keep=a["after_lp"], frozen=b["after_lp"]))
    wins = sum(row["frozen"] < row["keep"] for row in rows)
    allowed = wins >= 2 and sum(row["frozen"] for row in rows) < sum(row["keep"] for row in rows)
    report = dict(proceed_to_online=allowed, wins=wins, stage_one=rows)
    base.write_json(output / "gate.json", report)
    print("GATE", json.dumps(report), flush=True)


def experiment(args):
    local.prepare_runtime()
    bank = make_bank(args.seed)
    local.verify_kernel(bank[0])
    root = args.output / f"seed{args.seed}"
    elite_search = args.mode == "direct_long_elite"
    destination = root / args.mode
    destination.mkdir(parents=True, exist_ok=True)
    end = destination / "result.json"
    if end.exists():
        return
    restart_file = destination / "state.pkl"
    extension = args.mode in {"frozen_sample", "online"}
    policy_mode = "online" if args.mode in {"direct_online", "direct_long_elite"} else args.mode
    if restart_file.exists():
        state = pickle.loads(restart_file.read_bytes())
    elif elite_search:
        from run_replay_group_ppo import initialize_elite_branch

        source = root / "direct_online"
        state = pickle.loads((source / "state.pkl").read_bytes())
        assert state["stats"]["evaluations"] == FIRST_BUDGET * 2
        identifier = f"policy_{state['updates']:04d}.pt"
        copy2(source / identifier, destination / identifier)
        initialize_elite_branch(state)
        state["seconds"] = 0.0
        atomic_pickle(restart_file, state)
    elif extension:
        assert base.read_rows(args.output / "gate.json")["proceed_to_online"]
        state = pickle.loads((root / "frozen/state.pkl").read_bytes())
        assert state["stats"]["evaluations"] == FIRST_BUDGET
        state.update(seconds=0., updates=0)
        atomic_pickle(restart_file, state)
    else:
        state = state_for(bank)
    state["previous_seconds"] = state["seconds"]
    start_at = FIRST_BUDGET if extension else 0
    budget = FIRST_BUDGET * 2 if extension or args.mode == "direct_online" else FIRST_BUDGET
    options = SimpleNamespace(mode="random_center" if args.mode == "keep" else "ppo_order",
                              seed=args.seed, budget=budget, start_at=start_at,
                              reference=local.starting_layouts(args.seed)[0].score,
                              train_policy=policy_mode == "online")
    if elite_search:
        from run_replay_group_ppo import MIN_GAIN, elite_extension_schedule, extension_milestones

        first, window = elite_extension_schedule(1)
        budget = 65536
        options.start_at = FIRST_BUDGET * 2
        options.budget = budget
        options.elite_search = True
        options.first_check, options.window, options.minimum_gain = first, window, MIN_GAIN
        options.milestones = extension_milestones(budget, first, window)
    count = len(bank[0].order) * 30 // 100
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        pool.submit(len, ()).result()
        context = nullcontext(None)
        if args.mode != "keep":
            checkpoint = destination / f"policy_{state['updates']:04d}.pt"
            if policy_mode == "online" and state["updates"] and not checkpoint.exists():
                raise RuntimeError("Missing continuation policy")
            policy_script = Path(__file__).with_name("replay_bc_online_policy.py")
            flags = ["--mode", policy_mode, "--seed", str(args.seed), "--archive", str(EXPERT / "models.pt"),
                     "--checkpoint", str(checkpoint)]
            context = subprocess.Popen([TORCH, "-u", str(policy_script), *flags], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, text=True)
        with context as policy:
            if policy is not None:
                print("POLICY", json.loads(policy.stdout.readline()), flush=True)
            try:
                stop = local.run(options, pool, state, bank, policy, destination, count)
            finally:
                if policy is not None:
                    policy.stdin.close()
    converged = elite_search and stop["stop_reason"] == "converged"
    metrics = local.score_snapshot(state["best"], args.seed, destination, state["history"], "best",
                                   converged=converged)
    if elite_search:
        assert stop["stop_reason"] in {"converged", "decode_cap"}
        assert FIRST_BUDGET * 2 < state["stats"]["evaluations"] <= budget
        metrics.update(stop_reason=stop["stop_reason"], window_gain=stop["window_gain"])
    else:
        assert state["stats"]["evaluations"] == budget
    base.write_json(end, dict(metrics, **state["stats"], seconds=state["seconds"], mode=args.mode))
    print("FINAL", metrics, state["stats"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("keep", "frozen", "frozen_sample", "online", "direct_online", "direct_long_elite", "gate"))
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.mode == "gate":
        gate(args.output)
    elif args.seed is not None:
        experiment(args)
    else:
        parser.error("--seed is required for search modes")


if __name__ == "__main__":
    main()


"""Generate expert replay labels and compare two one-decode supervised policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

import learned_order_search as base
import run_local_replay_ppo as local
from run_single_decode_ppo import Layout, digest

ROOT = Path("result/supervised_replay_order_adaptec2_20261204")
SEEDS = (2026, 2027, 2028)


def shape_candidates(order, slots, features, seed, count):
    rng = np.random.default_rng(seed)
    raw = rng.uniform(-1., 1., size=(count, 8))
    raw *= np.resize(np.array([.20, .65, 1.60]), count)[:, None]
    raw[0] = 0
    actions, orders = [], []
    seen = set()
    for action in raw:
        revised = local.update_replay_order(order, slots, features, action)
        key = digest(revised)
        if key not in seen:
            actions.append(action)
            orders.append(revised)
            seen.add(key)
    return np.asarray(actions), orders


def evaluate_order(parent, chosen, order):
    candidate = Layout(order, parent.weights, parent.xy, parent.angles, parent.score)
    return local.replay((candidate, chosen))[2]


def label_scene(task):
    seed, parent_index, context_index, parent, count = task
    attempt = 10000 + 19 * parent_index + context_index
    lane = {"layout": parent, "stagnant": 0, "attempt": attempt}
    reference = REFERENCES[seed]
    state, sets = local.order_context([lane], seed, len(parent.order) * 30 // 100, reference)
    chosen, slots, features = sets[0]
    actions, orders = shape_candidates(parent.order, slots, features, [seed, parent_index, context_index], count)
    scores = [evaluate_order(parent, chosen, order) for order in orders]
    return state[0]["scalars"], chosen, slots, features, actions, np.asarray(scores)


def partition(layout):
    key = int.from_bytes(digest(layout.xy, layout.angles), "little") % 100
    return 0 if key < 60 else 1 if key < 80 else 2


def summarize(gains, scores, parent, seed):
    return dict(mean_gain=float(gains.mean()), median_gain=float(np.median(gains)),
                improves=int((gains > 0).sum()), legal=int(np.isfinite(scores).sum()),
                comparable_scenes=len(gains), average_relative_gain_pct=float(100 * (gains / parent).mean()),
                by_seed={str(s): dict(count=int((seed == s).sum()),
                                      mean_gain=float(gains[seed == s].mean())) for s in SEEDS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--scenes-per-layout", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    local.prepare_runtime()
    banks = {seed: local.starting_layouts(seed) for seed in SEEDS}
    global REFERENCES
    REFERENCES = {seed: bank[0].score for seed, bank in banks.items()}
    tasks = []
    for seed, bank in banks.items():
        local.verify_kernel(bank[0])
        tasks.extend((seed, i, j, parent, args.candidates) for i, parent in enumerate(bank)
                     for j in range(args.scenes_per_layout))
    splits = np.array([partition(parent) for _, _, _, parent, _ in tasks])
    seeds = np.array([item[0] for item in tasks])
    parents = np.array([item[3].score for item in tasks])
    source_keys = [digest(item[3].xy, item[3].angles).hex() for item in tasks]
    for split in (0, 1, 2):
        assert all(np.any((seeds == seed) & (splits == split)) for seed in SEEDS)
    assert not (set(np.asarray(source_keys)[splits == 0]) & set(np.asarray(source_keys)[splits == 2]))
    print("DATASET", len(tasks), "scenes", np.bincount(splits).tolist(), "candidates", args.candidates, flush=True)

    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        results = []
        for result in pool.map(label_scene, tasks, chunksize=2):
            results.append(result)
            if len(results) % 64 == 0:
                print("LABELED", len(results), "elapsed_s", round(perf_counter() - start, 1), flush=True)
        state = np.asarray([row[0] for row in results], dtype=np.float32)
        actions = np.zeros((len(tasks), args.candidates, 8), dtype=np.float32)
        scores = np.full((len(tasks), args.candidates), np.inf)
        valid = np.zeros((len(tasks), args.candidates), dtype=bool)
        for i, result in enumerate(results):
            sampled, values = result[-2:]
            actions[i, :len(sampled)] = sampled
            scores[i, :len(sampled)] = values
            valid[i, :len(sampled)] = True

        gains = np.maximum(parents[:, None] - scores, 0)
        # Break ties in favor of preserving the original order and distinguish illegal outcomes.
        utility = 100 * gains / parents[:, None] - .12 * ~np.isfinite(scores)
        utility[:, 0] += 1e-5
        np.savez_compressed(args.output / "dataset.npz", state=state, actions=actions, utility=utility, valid=valid,
                            split=splits, scores=scores, seed=seeds, parent=parents, layout_key=source_keys)
        print("LABELS_READY", int(valid.sum()), "actual replay decodes", flush=True)
        torch = "/data0/cjy_cxsj/miniconda3/envs/cvpr/bin/python"
        subprocess.run([torch, "-u", str(Path(__file__).with_name("fit_replay_order_supervised.py")),
                        str(args.output)], check=True)
        with np.load(args.output / "predictions.npz") as predictions:
            bc_actions, rank_indices = predictions["bc"], predictions["rank"]
        test = np.flatnonzero(splits == 2)
        bc_tasks = []
        for i in test:
            parent = tasks[i][3]
            _, chosen, slots, features, *_ = results[i]
            order = local.update_replay_order(parent.order, slots, features, bc_actions[i])
            bc_tasks.append((parent, chosen, order))
        bc = np.array(list(pool.map(eval_prediction, bc_tasks)))

    rng = np.random.default_rng(4827)
    random_indices = np.asarray([rng.choice(np.flatnonzero(valid[i])) for i in test])
    oracle_indices = np.where(valid[test], utility[test], -np.inf).argmax(axis=1)
    assert np.all(valid[test, rank_indices[test]]) and np.all(valid[test, oracle_indices])
    methods = {"keep_order": scores[test, 0], "random_weights": scores[test, random_indices],
               "behavior_cloning": bc, "rank_candidates": scores[test, rank_indices[test]],
               "all_candidates": scores[test, oracle_indices]}
    states_test = parents[test]
    details = {name: summarize(np.maximum(states_test - outcome, 0), outcome, states_test, seeds[test])
               for name, outcome in methods.items()}
    baseline, oracle = methods["keep_order"], methods["all_candidates"]
    baseline_accepted = np.minimum(baseline, states_test)
    better = oracle < baseline_accepted
    report = dict(scenes=len(tasks), unique_layouts=len(set(source_keys)),
                  split_scenes=np.bincount(splits).tolist(), expert_decodes=int(valid.sum()),
                  candidates=args.candidates, test_best_beats_keep_order=int(better.sum()), metrics=details,
                  search_oracle_mean_gain_over_keep=float(np.maximum(baseline_accepted - oracle, 0).mean()),
                  seconds=round(perf_counter() - start, 1))
    np.savez_compressed(args.output / "held_out_outcomes.npz", scene_index=test, parent=states_test, **methods)
    base.write_json(args.output / "summary.json", report)
    print("FINAL", json.dumps(report), flush=True)


def eval_prediction(task):
    return evaluate_order(*task)


if __name__ == "__main__":
    main()


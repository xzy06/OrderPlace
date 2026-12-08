"""Measure the available replay-order improvements on strong archived layouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np

import learned_order_search as base
import run_local_replay_ppo as local
from run_single_decode_ppo import Layout, digest
from run_supervised_replay_order import evaluate_order, shape_candidates

ROOT = Path("result")
OUTPUT = ROOT / "elite_order_candidate_diagnostic_adaptec2_20261205"
SEEDS = (2026, 2027, 2028)
CANDIDATES = 64


def local_orders(order, slots, seed, count):
    rng = np.random.default_rng(seed)
    source = order[slots]
    seen, results = {digest(source)}, []
    for _ in range(count * 32):
        revised = source.copy()
        for _ in range(1 + int(rng.random() < .25)):
            start = int(rng.integers(len(source)))
            low, high = max(0, start - 8), min(len(source), start + 9)
            end = int(rng.integers(low, high - 1))
            end += end >= start
            left, right = sorted((start, end))
            if rng.random() < .5:
                revised[[left, right]] = revised[[right, left]]
            else:
                revised[left:right + 1] = np.roll(revised[left:right + 1], 1 if start == right else -1)
        key = digest(revised)
        if key in seen:
            continue
        seen.add(key)
        proposal = order.copy()
        proposal[slots] = revised
        results.append(proposal)
        if len(results) == count:
            return results
    raise RuntimeError("Insufficient unique local order edits")


def weights_orders(order, slots, features, seed, count):
    _, orders = shape_candidates(order, slots, features, seed, count + 1)
    if len(orders) < count + 1:
        _, supplemental = shape_candidates(order, slots, features, [*seed, 19], count * 4)
        seen = {digest(candidate) for candidate in orders}
        for candidate in supplemental:
            key = digest(candidate)
            if key not in seen:
                orders.append(candidate)
                seen.add(key)
            if len(orders) == count + 1:
                break
    assert len(orders) == count + 1 and np.array_equal(orders[0], order)
    return orders[1:]


def best_parents(seed):
    name = f"seed{seed}"
    group = ROOT / "replay_group_ppo_adaptec2_20261204" / name
    series = (
        ("ppo_30_elite", group / "long_elite/online"),
        ("ppo_60_to_30", group / "ratio_schedule/switch30"),
        ("ppo_group_long", group / "long/online"),
        ("fixed_30_16384", ROOT / "local_replay_order_scale_20261204" / name / "replay30/random_center"),
        ("fixed_30_4096", ROOT / "local_replay_ppo_adaptec2_20261204" / name / "replay30/random_center"),
        ("teacher_ppo_long", ROOT / "replay_teacher_ppo_adaptec2_20261204" / name / "long/teacher_ppo"),
    )
    distinct = {}
    for label, run in series:
        data = pickle.loads((run / "state.pkl").read_bytes())
        layout = data["best"]
        result = base.read_rows(run / "result.json")
        assert layout.score == result["final_hpwl"]
        distinct.setdefault(digest(layout.xy, layout.angles), (label, layout))
    ordered = sorted(distinct.values(), key=lambda pair: pair[1].score)
    assert len(ordered) >= 3
    return ordered[:3]


def measure(task):
    seed, parent_id, scene, parent = task
    lane = {"layout": parent, "attempt": 50000 + scene, "stagnant": 0}
    _, info = local.order_context([lane], seed, len(parent.order) * 30 // 100, parent.score)
    chosen, slots, features = info[0]
    rng_seed = [seed, parent_id, scene]
    weights = weights_orders(parent.order, slots, features, [*rng_seed, 1], CANDIDATES)
    edited = local_orders(parent.order, slots, [*rng_seed, 2], CANDIDATES)
    original = evaluate_order(parent, chosen, parent.order)
    scores = np.array([[evaluate_order(parent, chosen, order) for order in candidates]
                       for candidates in (weights, edited)])
    family_edits = np.array([[np.count_nonzero(order[slots] != parent.order[slots]) for order in candidates]
                            for candidates in (weights, edited)])
    return original, scores, family_edits


def summarize(mask, parents, originals, scores, edits):
    parent = parents[mask]
    original = originals[mask]
    reference = np.minimum(parent, original)
    count = len(parent)
    rows = {}
    for idx, label in enumerate(("eight_weights", "local_edits")):
        family = scores[mask, idx]
        gain = np.maximum(0, reference - family.min(axis=1))
        rows[label] = dict(wins=int((gain > 0).sum()),
                           mean_extra_gain=float(gain.mean()), median_extra_gain=float(np.median(gain)),
                           mean_extra_gain_pct=float((100 * gain / parent).mean()),
                           gain_when_wins=float(gain[gain > 0].mean()) if (gain > 0).any() else 0.,
                           legal_pct=float(np.isfinite(family).mean() * 100),
                           median_changed_macros=float(np.median(edits[mask, idx])))
    best = np.minimum(reference[:, None], scores[mask].min(axis=-1))
    rows["paired"] = {"weights_win": int((best[:, 0] < best[:, 1]).sum()),
                      "ties": int((best[:, 0] == best[:, 1]).sum()),
                      "edits_win": int((best[:, 1] < best[:, 0]).sum())}
    rows["scenes"] = count
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--scenes", type=int, default=16)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    opts = parser.parse_args()
    opts.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    local.prepare_runtime()
    tasks, sources = [], []
    for seed in SEEDS:
        for i, (label, parent) in enumerate(best_parents(seed)):
            local.verify_kernel(parent)
            sources.append(dict(seed=seed, parent_index=i, source=label, lp_before=parent.score))
            tasks.extend((seed, i, scene, parent) for scene in range(opts.scenes))
    print("PARENTS", json.dumps(sources), flush=True)
    with ProcessPoolExecutor(opts.workers, mp_context=mp.get_context("fork")) as pool:
        results = []
        for result in pool.map(measure, tasks):
            results.append(result)
            if len(results) % 24 == 0:
                print("MEASURED", len(results), flush=True)
    original = np.asarray([item[0] for item in results])
    scores = np.stack([item[1] for item in results])
    edits = np.stack([item[2] for item in results])
    seeds = np.asarray([item[0] for item in tasks])
    parent_ids = np.asarray([item[1] for item in tasks])
    parents = np.asarray([item[3].score for item in tasks])
    np.savez_compressed(opts.output / "scores.npz", original=original, scores=scores, edits=edits,
                        seed=seeds, parent_ids=parent_ids, parent=parents)
    report = dict(total_decodes=len(results) * (1 + 2 * CANDIDATES), candidates_per_family=CANDIDATES,
                  sources=sources, aggregate=summarize(np.ones(len(tasks), dtype=bool), parents, original, scores, edits),
                  by_seed={str(seed): summarize(seeds == seed, parents, original, scores, edits) for seed in SEEDS},
                  seconds=round(perf_counter() - started, 1))
    base.write_json(opts.output / "result.json", report)
    print("FINAL", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()


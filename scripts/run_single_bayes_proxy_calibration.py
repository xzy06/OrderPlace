"""Calibrate single-orientation, no-LP Bayesian scores against two replay endpoints."""
import argparse
import concurrent.futures
import multiprocessing as mp
from pathlib import Path
import random
from time import perf_counter

import numpy as np

import learned_order_search as orders
import run_c2f_basin_search as basin
import run_local_replay_ppo as local
from run_single_decode_ppo import Layout, digest

ARCHIVE = Path("result/learned_order_bayes_1024_top12_20261203")
ROOT = Path("result/c2f_single_bayes_proxy_20261207")
RANKS = (1, 6, 20, 55, 140, 320)
SEEDS = (913, 914, 915)
NEAR = "swap100"


def weights_bank(dataset):
    for seed in SEEDS:
        path = ARCHIVE / f"{dataset}_single" / f"seed{seed}"
        conf = orders.read_rows(path / "config.json")
        assert conf["orientations"] == 1 and not conf["kim_lp"]
        rows = sorted(((i, x) for i, x in enumerate(orders.read_rows(path / "bayes.json"), 1)
                       if x["score"] is not None), key=lambda item: item[1]["score"])
        unique = {}
        for i, row in rows:
            weights = row["weights"]
            order = orders.weighted_order(weights, local.STATIC, local.CONNECTIONS)
            unique.setdefault(digest(order), (i, weights, order, row["score"]))
        facts = list(unique.values())
        for rank in RANKS:
            trial, weights, order, score = facts[rank - 1]
            yield seed, conf["inner_seed"], rank, trial, weights, order, score


def random_block(parent, rng, begin, end, warm):
    n = len(parent.order)
    for step in range(begin, end):
        low, high = basin.HIGH_RIPUP if step < warm else basin.LOW_RIPUP
        chosen = np.array(rng.sample(range(n), max(1, int(n * rng.uniform(low, high)))))
        child = basin.proposal(parent, parent.order, chosen)
        if child.score < parent.score:
            parent = child
    return parent


def report_score(parent, elapsed):
    return dict(hpwl=parent.score, seconds=round(elapsed, 4))


def c2f_search(init, state, init_seconds):
    short = {}
    rng = random.Random()
    rng.setstate(state)
    current, begin = init, 0
    started = perf_counter()
    curve = []
    for end in (100, 200, 300, 2500, *range(7500, 42501, 5000)):
        current = random_block(current, rng, begin, end, 2500)
        elapsed = perf_counter() - started
        if end in (100, 300):
            short[f"c2f{end}"] = report_score(current, init_seconds + elapsed)
        elif end == 200:
            clone = random.Random()
            clone.setstate(rng.getstate())
            t = perf_counter()
            staged = random_block(current, clone, 200, 300, 200)
            short["c2f_staged300"] = report_score(staged, init_seconds + elapsed + perf_counter() - t)
            started += perf_counter() - t
        if end >= 2500:
            curve.append((end, current.score))
            if len(curve) > 1 and (curve[-2][1] - current.score) / curve[-2][1] < .005:
                return short, dict(hpwl=current.score, evaluations=end, stop="converged", curve=curve), current
        begin = end
    return short, dict(hpwl=current.score, evaluations=end, stop="cap", curve=curve), current


def restart_block(elites, rng, count, segment, *, high_trials=None, high_replays=0,
                  best_history=False):
    parent = elites[0 if best_history else segment % len(elites)]
    if high_trials is None:
        current = basin.escape(parent, rng, local.CONNECTIONS)
        escaped = current is not parent
        for step in range(16, count):
            chosen = basin.sample_subset(current, rng, "restart", step, local.CONNECTIONS)
            child = basin.proposal(current, current.order, chosen)
            if child.score < current.score:
                current = child
    else:
        best = None
        n = len(parent.order)
        for _ in range(high_trials):
            size = max(1, int(n * rng.uniform(*basin.HIGH_RIPUP)))
            selected = np.array(rng.sample(range(n), size))
            child = basin.proposal(parent, parent.order, selected)
            if np.isfinite(child.score) and (best is None or child.score < best.score):
                best = child
        current = parent if best is None else best
        escaped = best is not None
        current = random_block(current, rng, high_trials, count, high_trials + high_replays)
    signature = digest(current.order, current.xy)
    if all(digest(x.order, x.xy) != signature for x in elites):
        elites.append(current)
        elites.sort(key=lambda item: item.score)
        del elites[3:]
    return int(escaped)


def finish_short_restart(early, rng):
    elites = [early]
    escaped = restart_block(elites, rng, 60, 0)
    return elites[0], escaped


def restart_search(init, state, init_seconds):
    rng = random.Random()
    rng.setstate(state)
    started = perf_counter()
    early = random_block(init, rng, 0, 40, 200)
    warm40_seconds = perf_counter() - started
    branch = random.Random()
    branch.setstate(rng.getstate())
    first, short_escapes = finish_short_restart(early, branch)
    elapsed_common = perf_counter() - started
    short = {"restart100": report_score(first, init_seconds + elapsed_common)}
    started = perf_counter()
    warm = random_block(early, rng, 40, 200, 200)
    shared_time = init_seconds + warm40_seconds
    long_elites = [warm]
    mini = random.Random()
    mini.setstate(rng.getstate())
    elites = [warm]
    for epoch in range(3):
        short_escapes += restart_block(elites, mini, 100, epoch)
        if epoch in (0, 2):
            short[f"restart{300 + 100 * epoch}"] = report_score(
                elites[0], shared_time + perf_counter() - started)
    curve = [(200, warm.score)]
    escapes = 0
    for epoch in range(21):
        end = 200 + 2000 * (epoch + 1)
        escapes += restart_block(long_elites, rng, 2000, epoch)
        score = long_elites[0].score
        curve.append((end, score))
        if epoch >= 5 and (curve[-4][1] - score) / curve[-4][1] < .005:
            return short, dict(hpwl=score, evaluations=end, stop="converged",
                               curve=curve, escapes=escapes, short_escapes=short_escapes), long_elites[0]
    return short, dict(hpwl=score, evaluations=end, stop="cap",
                       curve=curve, escapes=escapes, short_escapes=short_escapes), long_elites[0]


def run_candidate(task):
    seed, inner, rank, trial_id, weights, order, archived = task
    started = perf_counter()
    trial = local.engine.initialize("single_proxy", order, inner, 100)
    init_seconds = perf_counter() - started
    assert np.isfinite(trial.score) and not np.any(trial.angles)
    initial = Layout(order, np.asarray(weights), trial.xy, trial.angles, trial.score)
    state = trial.rng.getstate()
    started = perf_counter()
    local.engine.advance((trial, 100, False))
    assert trial.score == archived, (seed, trial_id, trial.score, archived)
    signals = {NEAR: report_score(trial, init_seconds + perf_counter() - started)}
    c2f_short, c2f, _ = c2f_search(initial, state, init_seconds)
    r_short, restart, _ = restart_search(initial, state, init_seconds)
    signals.update(c2f_short)
    signals.update(r_short)
    return dict(seed=seed, inner_seed=inner, trial=trial_id, rank=rank, weights=weights,
                initial=initial.score, signals=signals, c2f=c2f, restart=restart)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("adaptec1", "adaptec2"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    local.prepare_runtime(args.dataset, 1)
    output = args.output / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    tasks = list(weights_bank(args.dataset))
    pending = [x for x in tasks if not (output / f"seed{x[0]}_rank{x[2]}.json").exists()]
    print("READY", args.dataset, len(pending), flush=True)
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        futures = [pool.submit(run_candidate, task) for task in pending]
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            orders.write_json(output / f"seed{row['seed']}_rank{row['rank']}.json", row)
            print("DONE", row["seed"], row["rank"], row["c2f"]["hpwl"], row["restart"]["hpwl"],
                  row["c2f"]["evaluations"], row["restart"]["evaluations"], flush=True)
    results = [orders.read_rows(output / f"seed{x[0]}_rank{x[2]}.json") for x in tasks]
    orders.write_json(output / "results.json", results)
    print("COMPLETE", args.dataset, len(results), flush=True)


if __name__ == "__main__":
    main()

"""Run two-stage, eight-weight Bayesian order search without rotation or LP."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import random
from time import perf_counter

import numpy as np

import learned_order_search as orders
from run_c2f_basin_search import EPOCH as RESTART_ROUND, HIGH_RIPUP, LOW_RIPUP, PLATEAU_GAIN, PLATEAU_WINDOW
import run_local_replay_ppo as local
from run_single_bayes_proxy_calibration import (
    SEEDS, c2f_search, random_block, restart_block,
)
from run_single_decode_ppo import Layout

ROOT = Path("result/c2f_single_bayes_formal_20261207")
RESTART_ROOT = Path("result/c2f_single_bayes_restart_fixed_order_20261208")
INNER_SEEDS = dict(zip(SEEDS, (2026, 2027, 2028), strict=True))
SHORT_HIGH = 50
SHORT_TOTAL = 100
HIGH_TRIALS = 64


def short_c2f(task):
    order, seed = task
    start = perf_counter()
    trial = local.engine.initialize("c2f_short", order, seed, 100)
    if not np.isfinite(trial.score):
        return dict(score=None, before_lp=None, seconds=perf_counter() - start)
    parent = Layout(order, np.zeros(8), trial.xy, trial.angles, trial.score)
    child = random_block(parent, trial.rng, 0, 300, 200)
    return dict(score=child.score, before_lp=child.score, seconds=perf_counter() - start,
                legal_initializations=trial.legal_initializations)


def short_restart(task):
    order, seed = task
    start = perf_counter()
    trial = local.engine.initialize("restart_short", order, seed, 100)
    if not np.isfinite(trial.score):
        return dict(score=None, before_lp=None, seconds=perf_counter() - start)
    parent = Layout(order, np.zeros(8), trial.xy, trial.angles, trial.score)
    child = random_block(parent, trial.rng, 0, SHORT_TOTAL, SHORT_HIGH)
    return dict(score=child.score, before_lp=child.score, seconds=perf_counter() - start,
                legal_initializations=trial.legal_initializations)


def simplified_restart_search(initial, rng_state, *, best_history=False,
                              high_trials=HIGH_TRIALS, high_replays=0, switch_after=None):
    rng = random.Random()
    rng.setstate(rng_state)
    elites = [initial]
    curve = [(0, initial.score)]
    escapes = 0
    window_rounds = PLATEAU_WINDOW // RESTART_ROUND
    stop = "cap"
    for epoch in range(21):
        end = RESTART_ROUND * (epoch + 1)
        if switch_after is None:
            escapes += restart_block(elites, rng, RESTART_ROUND, epoch, high_trials=high_trials,
                                     high_replays=high_replays, best_history=best_history)
        else:
            elites[0] = random_block(elites[0], rng, end - RESTART_ROUND, end, switch_after)
        score = elites[0].score
        curve.append((end, score))
        if epoch + 1 >= 2 * window_rounds:
            previous = curve[-1 - window_rounds][1]
            if (previous - score) / previous < PLATEAU_GAIN:
                stop = "converged"
                break
    return dict(hpwl=elites[0].score, evaluations=end, stop=stop, curve=curve, escapes=escapes), elites[0]


def long_trial(task, *, best_history=False, high_trials=HIGH_TRIALS, high_replays=0, switch_after=None):
    row, rank, inner_seed, route, proxy, output = task
    folder = output / f"rank{rank:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    summary = folder / "result.json"
    if summary.exists():
        return orders.read_rows(summary)
    engine = local.engine
    order = np.array(row["order"])
    started = perf_counter()
    trial = engine.initialize("long", order, inner_seed, 100)
    assert np.isfinite(trial.score) and not np.any(trial.angles)
    initial = Layout(order, np.array(row["weights"]), trial.xy, trial.angles, trial.score)
    if route == "c2f":
        proxies, result, final = c2f_search(initial, trial.rng.getstate(), perf_counter() - started)
        assert proxies[proxy]["hpwl"] == row["score"]
    else:
        result, final = simplified_restart_search(initial, trial.rng.getstate(), best_history=best_history,
                                                  high_trials=high_trials, high_replays=high_replays,
                                                  switch_after=switch_after)
    engine.check_layout(engine.adapter, final.xy, final.angles, engine.oriented, final.score)
    assert not np.any(final.angles) and final.score == result["hpwl"]
    with (folder / "layout.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["macro", "x", "y", "orientation_degrees"])
        writer.writerows((name, *(xy * engine.step), 0) for name, xy in zip(engine.names, final.xy, strict=True))
    orders.write_json(folder / "final_order.json", [engine.names[i] for i in final.order])
    result.update(rank=rank, short_score=row["score"], initial_score=initial.score, inner_seed=inner_seed,
                  weights=row["weights"], seconds=perf_counter() - started, artifact=str(folder))
    orders.write_json(summary, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=(
        "adaptec1", "adaptec2", "adaptec3", "adaptec4", "bigblue1", "bigblue2", "bigblue3", "bigblue4",
    ))
    parser.add_argument("--route", required=True, choices=("c2f", "restart"))
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--budget", type=int, default=1024)
    parser.add_argument("--finalists", type=int, default=12)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--restart-short", action="store_true",
                        help="Compatibility flag. The restart route always uses the two-tier short evaluation.")
    history = parser.add_mutually_exclusive_group()
    history.add_argument("--best-history-only", action="store_true",
                         help="Use the best historical layout as the parent in every restart round.")
    history.add_argument("--compare-best-history", action="store_true",
                         help="Run each restart finalist again using only the best historical parent.")
    args = parser.parse_args()
    if min(args.budget, args.finalists, args.workers, args.batch) < 1 or args.finalists > args.budget:
        parser.error("Budget, finalist count, workers and batch must be positive and finalists <= budget.")
    if args.restart_short and args.route != "restart":
        parser.error("--restart-short is only defined for the restart route.")
    if (args.best_history_only or args.compare_best_history) and args.route != "restart":
        parser.error("History parent options are only defined for the restart route.")
    root = args.output or (RESTART_ROOT if args.route == "restart" else ROOT)
    output = root / args.dataset / args.route / f"seed{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    inner = INNER_SEEDS[args.seed]
    proxy, evaluate = {
        "c2f": ("c2f_staged300", short_c2f),
        "restart": ("replay_two_tier100", short_restart),
    }[args.route]
    config = dict(dataset=args.dataset, route=args.route, seed=args.seed, inner_seed=inner,
                  budget=args.budget, finalists=args.finalists, workers=args.workers, batch=args.batch,
                  orientations=1, kim_lp=False, weight_dimensions=8, stage_fraction=.2, initializations=100,
                  proxy=proxy)
    if args.route == "restart":
        config["replay"] = dict(high_ratio=list(HIGH_RIPUP), low_ratio=list(LOW_RIPUP),
                                short_high=SHORT_HIGH, short_low=SHORT_TOTAL - SHORT_HIGH,
                                warmup=0, round_high=HIGH_TRIALS,
                                round_low=RESTART_ROUND - HIGH_TRIALS, sampling="global_uniform",
                                shuffle_order=False, kick_filter="legal_only")
    primary_policy = "best_history" if args.best_history_only else "rotate_top3"
    if args.best_history_only:
        config["restart_parent_policies"] = [primary_policy]
    elif args.compare_best_history:
        config["restart_parent_policies"] = ["rotate_top3", "best_history"]
    settings = output / "config.json"
    if settings.exists() and json.loads(settings.read_text()) != config:
        raise RuntimeError("The existing result folder uses a different configuration")
    if (output / "result.json").exists():
        return
    orders.write_json(settings, config)
    local.prepare_runtime(args.dataset, 1)
    path = output / "bayes.json"
    common_path = output / "sobol32.json"
    rows = orders.read_rows(path)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        if not rows:
            common = orders.read_rows(common_path)
            orders.weight_search(pool, common_path, common, min(32, args.budget), inner, args.seed,
                                 "random", (local.STATIC, local.CONNECTIONS), args.batch, evaluate)
            rows = common
        orders.weight_search(pool, path, rows, args.budget, inner, args.seed, "bayes",
                             (local.STATIC, local.CONNECTIONS), args.batch, evaluate)
        orders.write_json(path, rows)
        selected = sorted((r for r in rows if r["score"] is not None), key=lambda r:r["score"])[:args.finalists]
        if len(selected) != args.finalists:
            raise RuntimeError("Not enough legal Bayesian candidates")
        print("SHORT_COMPLETE", len(rows), "legal", sum(r["score"] is not None for r in rows), flush=True)
        variants = {primary_policy: output / "long"}
        if args.compare_best_history:
            variants["best_history"] = output / "long_best_history"
        tasks = {
            pool.submit(long_trial, (row, rank, inner, args.route, proxy, folder),
                        best_history=(policy == "best_history")): policy
            for policy, folder in variants.items() for rank, row in enumerate(selected, 1)
        }
        results = {policy: [] for policy in variants}
        for future in as_completed(tasks):
            row = future.result()
            policy = tasks[future]
            results[policy].append(row)
            print("FINALIST", row["rank"], row["hpwl"], row["evaluations"], row["stop"], policy, flush=True)
    finalist_results = {}
    for policy, candidates in results.items():
        finalists = sorted(candidates, key=lambda row: row["rank"])
        finalist_results[policy] = dict(best=min(finalists, key=lambda row: row["hpwl"]), finalists=finalists)
    summary = dict(config=config, **finalist_results[primary_policy])
    if args.compare_best_history:
        summary["best_history"] = finalist_results["best_history"]
    orders.write_json(output / "result.json", summary)
    print("COMPLETE", *(f"{policy}={result['best']['hpwl']}" for policy, result in finalist_results.items()),
          flush=True)


if __name__ == "__main__":
    main()

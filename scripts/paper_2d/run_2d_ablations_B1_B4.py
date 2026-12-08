"""2D Paper Ablations B1-B4 (strictly aligned with 16+484+1500 single-orientation no-LP)."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import qmc, spearmanr

import learned_order_search as orders
import run_local_replay_ppo as local
import run_single_bayes_replay as run
from run_single_bayes_proxy_calibration import random_block
from run_single_decode_ppo import Layout
from benchmark_orientation_order import get_placedb

HIGH_KICKS = 16
HIGH_GREEDY = 484


def short_init_only(task):
    order, seed = task
    start = perf_counter()
    trial = local.engine.initialize("init_only", order, seed, 100)
    if not np.isfinite(trial.score):
        return dict(score=None, seconds=perf_counter() - start)
    return dict(score=float(trial.score), seconds=perf_counter() - start)


def short_low_only(task):
    order, seed = task
    start = perf_counter()
    trial = local.engine.initialize("low_only", order, seed, 100)
    if not np.isfinite(trial.score):
        return dict(score=None, seconds=perf_counter() - start)
    parent = Layout(order, np.zeros(8), trial.xy, trial.angles, trial.score)
    child = random_block(parent, trial.rng, 0, 100, 0)
    return dict(score=float(child.score), seconds=perf_counter() - start)


def weight_search_4d(pool, path, rows, budget, seed, experiment_seed, method, model_features, batch_size, evaluate):
    stat, conn = model_features
    seen = {tuple(row["order"]) for row in rows}
    while len(rows) < budget:
        count = len(rows)
        rng = np.random.default_rng([experiment_seed, count, 23])
        base = qmc.Sobol(d=4, scramble=True, seed=rng).random_base2(10) * 2 - 1
        measured = [row for row in rows if row["score"] is not None]
        if method == "bayes" and len(measured) >= 8:
            best = min(measured, key=lambda row: row["score"])
            local_pts = np.clip(np.asarray(best["weights4"]) + rng.normal(0, 0.2, (256, 4)), -1, 1)
            options = np.vstack((base, local_pts))
            ei = orders.acquisition(
                np.array([row["weights4"] for row in measured]),
                np.array([row["score"] for row in measured]),
                options,
            )
        else:
            options, ei = base, np.ones(len(base))
        probes = []
        duplicates = 0
        while len(probes) < min(batch_size, budget - count):
            if ei.max() < 0:
                raise RuntimeError("4D proposal pool exhausted before finding unique weighted orders")
            candidate = int(np.argmax(ei))
            w4 = options[candidate]
            ei[candidate] = -1
            w8 = np.concatenate([w4, w4])
            order = orders.weighted_order(w8, stat, conn).tolist()
            key = tuple(order)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            probes.append(dict(weights4=w4.tolist(), weights=w8.tolist(), order=order,
                               duplicates_since_previous=duplicates))
            duplicates = 0
            if method == "bayes":
                d2 = np.square(options - w4).sum(axis=1)
                ei *= 1 - np.exp(-d2 / 0.04)
        orders.publish_batch(pool, probes, rows, path, seed, f"{method}_4d", evaluate)


def run_b1(args, output):
    """B1: Fixed heuristic orders (Area-desc, Area+Deg-desc, plus Area-desc C2F)."""
    summary_path = output / "result.json"
    if summary_path.exists():
        print("SKIP_DONE", summary_path, flush=True)
        return
    local.prepare_runtime(args.dataset, 1)
    inner = run.INNER_SEEDS[args.seed]
    names = local.engine.names
    db = get_placedb(args.dataset)
    areas = np.array([db.node_info[n]["x"] * db.node_info[n]["y"] for n in names], dtype=float)
    area_desc = np.argsort(-areas, kind="mergesort").tolist()
    area_deg_score = local.STATIC[:, 0] + local.STATIC[:, 2]
    area_deg_desc = np.argsort(-area_deg_score, kind="mergesort").tolist()

    specs = [
        ("area_desc_restart", area_desc),
        ("area_deg_desc_restart", area_deg_desc),
    ]
    results = {}
    with ProcessPoolExecutor(min(2, args.workers), mp_context=mp.get_context("fork")) as pool:
        futs = {}
        for idx, (label, order) in enumerate(specs, 1):
            row = dict(order=order, weights=[0.0] * 8, score=None)
            fut = pool.submit(
                run.long_trial,
                (row, idx, inner, "restart", "replay_two_tier100", output / label),
                best_history=True,
                high_trials=HIGH_KICKS,
                high_replays=HIGH_GREEDY,
            )
            futs[fut] = label
        for fut in as_completed(futs):
            label = futs[fut]
            r = fut.result()
            results[label] = r
            print("B1", args.dataset, args.seed, label, r["hpwl"], r["evaluations"], round(r["seconds"], 1), flush=True)
    orders.write_json(summary_path, dict(dataset=args.dataset, seed=args.seed, inner_seed=inner, results=results))


def run_b2_or_b3(args, output, mode):
    """B2: Random 1024 8D weights; B3: 1-stage 4D BO."""
    summary_path = output / "result.json"
    if summary_path.exists():
        print("SKIP_DONE", summary_path, flush=True)
        return
    local.prepare_runtime(args.dataset, 1)
    inner = run.INNER_SEEDS[args.seed]
    search_path = output / f"{mode}_short.json"
    sobol_path = output / f"{mode}_sobol32.json"
    rows = orders.read_rows(search_path)
    t0 = perf_counter()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        if mode == "b2":
            orders.weight_search(pool, search_path, rows, args.budget, inner, args.seed, "random",
                                 (local.STATIC, local.CONNECTIONS), args.batch, run.short_restart)
        else:
            if not rows:
                common = orders.read_rows(sobol_path)
                weight_search_4d(pool, sobol_path, common, min(32, args.budget), inner, args.seed, "random",
                                 (local.STATIC, local.CONNECTIONS), args.batch, run.short_restart)
                rows = common
            weight_search_4d(pool, search_path, rows, args.budget, inner, args.seed, "bayes",
                             (local.STATIC, local.CONNECTIONS), args.batch, run.short_restart)
        orders.write_json(search_path, rows)
        short_seconds = perf_counter() - t0
        selected = sorted((r for r in rows if r["score"] is not None), key=lambda r: r["score"])[:args.finalists]
        if len(selected) < args.finalists:
            raise RuntimeError(f"Only {len(selected)} legal candidates in {mode}")
        print(f"{mode.upper()}_SHORT_DONE", args.dataset, args.seed, len(rows),
              "best_short", selected[0]["score"], "sec", round(short_seconds, 1), flush=True)
        t1 = perf_counter()
        jobs = [
            pool.submit(
                run.long_trial,
                (row, rank, inner, "restart", "replay_two_tier100", output / "long"),
                best_history=True,
                high_trials=HIGH_KICKS,
                high_replays=HIGH_GREEDY,
            )
            for rank, row in enumerate(selected, 1)
        ]
        finalists = []
        for fut in as_completed(jobs):
            r = fut.result()
            finalists.append(r)
            print(f"{mode.upper()}_LONG", args.dataset, args.seed, r["rank"], r["hpwl"], r["evaluations"], flush=True)
        long_seconds = perf_counter() - t1
    finalists.sort(key=lambda r: r["rank"])
    best = min(finalists, key=lambda r: r["hpwl"])
    orders.write_json(summary_path, dict(
        mode=mode, dataset=args.dataset, seed=args.seed, inner_seed=inner,
        budget=args.budget, finalists_count=args.finalists,
        short_seconds=short_seconds, long_seconds=long_seconds,
        best=best, finalists=finalists,
    ))
    print(f"{mode.upper()}_COMPLETE", args.dataset, args.seed, "best", best["hpwl"], flush=True)


def run_b4(args, output):
    """B4: Short-eval proxy fidelity on adaptec3 (24 stratified orders)."""
    summary_path = output / "result.json"
    if summary_path.exists():
        print("SKIP_DONE", summary_path, flush=True)
        return
    src = Path(f"result/restart_fixed_order_bayes_best_ispd2005_20261208/{args.dataset}/restart/seed{args.seed}/bayes.json")
    all_rows = [r for r in json.loads(src.read_text()) if r["score"] is not None]
    all_rows.sort(key=lambda r: r["score"])
    # 16 top orders + 8 stratified across the rest
    top16 = all_rows[:16]
    rest = all_rows[16:]
    idxs = np.linspace(0, len(rest) - 1, 8, dtype=int)
    chosen = top16 + [rest[i] for i in idxs]

    local.prepare_runtime(args.dataset, 1)
    inner = run.INNER_SEEDS[args.seed]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        init_res = list(pool.map(short_init_only, [(np.asarray(r["order"]), inner) for r in chosen]))
        low_res = list(pool.map(short_low_only, [(np.asarray(r["order"]), inner) for r in chosen]))
        two_res = list(pool.map(run.short_restart, [(np.asarray(r["order"]), inner) for r in chosen]))
        jobs = [
            pool.submit(
                run.long_trial,
                (row, rank, inner, "restart", "replay_two_tier100", output / "long"),
                best_history=True,
                high_trials=HIGH_KICKS,
                high_replays=HIGH_GREEDY,
            )
            for rank, row in enumerate(chosen, 1)
        ]
        long_res = [f.result() for f in as_completed(jobs)]
    long_res.sort(key=lambda r: r["rank"])

    records = []
    for i, (r, s_init, s_low, s_two, lg) in enumerate(zip(chosen, init_res, low_res, two_res, long_res, strict=True), 1):
        records.append(dict(
            idx=i, orig_short=r["score"],
            init_only=s_init["score"], low_only=s_low["score"], two_tier=s_two["score"],
            long_hpwl=lg["hpwl"],
        ))

    def metrics(key):
        xs = np.array([rec[key] for rec in records], dtype=float)
        ys = np.array([rec["long_hpwl"] for rec in records], dtype=float)
        rho_all = float(spearmanr(xs, ys).statistic)
        rho_top16 = float(spearmanr(xs[:16], ys[:16]).statistic)
        winner_idx = int(np.argmin(ys))
        rank_of_winner = int(np.argsort(xs).tolist().index(winner_idx)) + 1
        return dict(rho_all24=rho_all, rho_top16=rho_top16, winner_proxy_rank=rank_of_winner,
                    winner_in_top6=rank_of_winner <= 6)

    stats = {k: metrics(k) for k in ("init_only", "low_only", "two_tier")}
    orders.write_json(summary_path, dict(dataset=args.dataset, seed=args.seed, stats=stats, records=records))
    print("B4_COMPLETE", args.dataset, args.seed, stats, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=("b1", "b2", "b3", "b4"))
    p.add_argument("--dataset", required=True, choices=("adaptec1", "adaptec2", "adaptec3"))
    p.add_argument("--seed", required=True, type=int, choices=(913, 914, 915))
    p.add_argument("--budget", type=int, default=1024)
    p.add_argument("--finalists", type=int, default=12)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    output = args.root / args.mode / args.dataset / f"seed{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "b1":
        run_b1(args, output)
    elif args.mode in ("b2", "b3"):
        run_b2_or_b3(args, output, args.mode)
    else:
        run_b4(args, output)


if __name__ == "__main__":
    main()

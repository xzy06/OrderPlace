"""Same-machine wall-clock convergence traces for native C2FPlace and EGPlace (single-orientation)."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np

GRID_MAP = {
    "adaptec1": (160, 72),
    "adaptec2": (158, 96),
    "adaptec3": (113, 216),
}


class _TimeUp(Exception):
    pass


def run_egplace(args, grid, step, extent):
    from canvas import Canvas, rotate_offset
    from place_modules import greedy_place
    from placedb import ClusterDB, PlaceDB
    from population import Population, Solution

    db = ClusterDB(PlaceDB(args.dataset))
    db.width = db.height = extent
    order = list(db.id_to_cluster)
    names = [db.cluster_info[i]["nodes"][0] for i in order]
    index = {idx: i for i, idx in enumerate(order)}
    shape = np.asarray([(db.cluster_info[c]["x"], db.cluster_info[c]["y"]) for c in order])
    dims = np.stack([shape, shape[:, ::-1]] * 2)
    footprints = np.ceil(dims / step).astype(int)
    starts, owners, offsets = [], [], []
    for net in db.net_info.values():
        starts.append(len(owners))
        for pin_id in sorted(net["pins"]):
            pin = db.pin_info[pin_id]
            i = index[pin["cluster"]]
            owners.append(i)
            offsets.append([dims[a, i] / 2 + rotate_offset(pin["x"], pin["y"], a) for a in range(4)])
    starts, owners, offsets = map(np.asarray, (starts, owners, offsets))

    def extract(sol):
        rows = np.array([(sol.position[c]["x"], sol.position[c]["y"], sol.position[c].get("angle", 0)) for c in order])
        p, a = rows[:, :2], rows[:, 2]
        legal = not sol.overlap.any() and (p >= 0).all() and (p + footprints[a, np.arange(len(rows))] <= grid).all()
        pins = step * p[owners] + offsets[np.arange(len(owners)), a[owners]]
        score = float((np.maximum.reduceat(pins, starts, axis=0) - np.minimum.reduceat(pins, starts, axis=0)).sum())
        return legal, score

    random.seed(args.seed)
    np.random.seed(args.seed)
    population = Population(5, w_r=0, w_o=0)
    best = np.inf
    t0 = perf_counter()
    init_n = 20
    last_iter = 0
    with (args.output / "trace.csv").open("w", buffering=1, newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["phase", "iter", "wall_seconds", "candidate_hpwl", "best_hpwl", "legal"])
        for i in range(1, init_n + args.max_iters + 1):
            if i <= init_n:
                cand = Solution(greedy_place(Canvas(db, grid=grid, track_rudy=False, four_orientations=False), order))
            else:
                parent = population.select()
                cand = parent.adjust_position(db, parent.select_module(db))
            legal, score = extract(cand)
            population.add(cand)
            if legal and score < best:
                best = score
            elapsed = perf_counter() - t0
            last_iter = i
            writer.writerow(["init" if i <= init_n else "ea", i, f"{elapsed:.3f}", f"{score:.2f}",
                             f"{best:.2f}" if np.isfinite(best) else "", int(legal)])
            if i % 200 == 0:
                print(f"EGPlace {args.dataset} s{args.seed} iter={i} t={elapsed:.1f}s best={best:.1f}", flush=True)
            if i > init_n and elapsed >= args.time_limit:
                break
    return dict(method="egplace", dataset=args.dataset, seed=args.seed, grid=grid, step=step,
                iters=last_iter, wall_seconds=perf_counter() - t0, best_hpwl=float(best))


def run_c2fplace(args, grid, step, extent):
    from c2fplace_ea import C2FPlaceEA
    from place_db import PlaceDB

    db = PlaceDB(args.dataset)
    db.chip_width = db.chip_height = extent
    db.global_grid_size = grid

    t0 = perf_counter()
    best_hpwl = [np.inf]
    count = [0]
    trace_file = (args.output / "trace.csv").open("w", buffering=1, newline="")
    writer = csv.writer(trace_file)
    writer.writerow(["phase", "iter", "wall_seconds", "candidate_hpwl", "best_hpwl", "legal"])

    class TimedC2F(C2FPlaceEA):
        def _evolve_population(self, population, best_ever, best_hpwl_individual, *rest):
            best_hpwl[0] = float(best_hpwl_individual.hpwl)
            elapsed = perf_counter() - t0
            writer.writerow(["init", 0, f"{elapsed:.3f}", f"{best_hpwl[0]:.2f}", f"{best_hpwl[0]:.2f}", 1])
            print(f"C2FPlace {args.dataset} s{args.seed} init_done t={elapsed:.1f}s best={best_hpwl[0]:.1f}", flush=True)
            return super()._evolve_population(population, best_ever, best_hpwl_individual, *rest)

    early = min(2500, args.max_iters // 2)
    solver = TimedC2F(
        db, pop_size=20, coarse_grid_size=grid, coarse_only=True, hpwl_only=True,
        lambda_cong=0, stage1_iters=early, stage2_iters=args.max_iters - early, stage3_iters=0,
        ripup_ratio_strategy="random_stage", seed=args.seed,
    )
    orig_mutate = solver._mutate

    def timed_mutate(genotype):
        cand = orig_mutate(genotype)
        count[0] += 1
        sc = float(cand[2]) if cand is not None and len(cand) >= 3 and np.isfinite(cand[2]) else np.inf
        legal = int(np.isfinite(sc))
        if legal and sc < best_hpwl[0]:
            best_hpwl[0] = sc
        elapsed = perf_counter() - t0
        if count[0] <= 50 or count[0] % 10 == 0 or (legal and sc == best_hpwl[0]):
            writer.writerow(["ea", count[0], f"{elapsed:.3f}", f"{sc:.2f}" if legal else "",
                             f"{best_hpwl[0]:.2f}", legal])
        if count[0] % 500 == 0:
            print(f"C2FPlace {args.dataset} s{args.seed} iter={count[0]} t={elapsed:.1f}s best={best_hpwl[0]:.1f}", flush=True)
        if elapsed >= args.time_limit:
            raise _TimeUp()
        return cand

    solver._mutate = timed_mutate
    try:
        solver.run(verbose=False, save_path=str(args.output / "native_best.pl"))
    except _TimeUp:
        pass
    finally:
        trace_file.close()
    return dict(method="c2fplace", dataset=args.dataset, seed=args.seed, grid=grid, step=step,
                iters=count[0], wall_seconds=perf_counter() - t0, best_hpwl=float(best_hpwl[0]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=("egplace", "c2fplace"))
    p.add_argument("--dataset", required=True, choices=("adaptec1", "adaptec2", "adaptec3"))
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--time-limit", type=float, default=1200.0)
    p.add_argument("--max-iters", type=int, default=20000)
    args = p.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "summary.json"
    if summary_path.exists():
        print("SKIP_DONE", summary_path, flush=True)
        return
    grid, step = GRID_MAP[args.dataset]
    extent = grid * step
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    os.chdir(source)
    res = run_egplace(args, grid, step, extent) if args.method == "egplace" else run_c2fplace(args, grid, step, extent)
    summary_path.write_text(json.dumps(res, indent=2))
    print("DONE", res, flush=True)


if __name__ == "__main__":
    main()

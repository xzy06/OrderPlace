"""Search fixed four-orientation macro orders with short, resumable inner EA runs."""
import argparse
import csv
import json
import multiprocessing as mp
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np


def mutate_order(order, rng, wide=False):
    child = order.copy()
    left, right = sorted(rng.sample(range(len(order)), 2))
    mode = rng.choice(("swap", "insert", "block"))
    if not wide:
        right = min(right, left + rng.randint(1, 24))
    if mode == "swap":
        child[[left, right]] = child[[right, left]]
    elif mode == "insert":
        shift = rng.choice((-1, 1))
        child[left:right + 1] = np.roll(child[left:right + 1], shift)
    else:
        width = min(right - left, rng.randint(2, 10))
        child[left:right + 1] = np.roll(child[left:right + 1], -width)
    return child, mode


def random_inputs(seed, count, grid, initializations):
    rng = random.Random(seed)
    guides = [np.array([(rng.randrange(grid), rng.randrange(grid))
                        for _ in range(count)]) for _ in range(initializations)]
    return guides, rng


@dataclass
class Trial:
    name: str
    order: np.ndarray
    seed: int
    rng: random.Random
    score: float = np.inf
    guide: np.ndarray = None
    xy: np.ndarray = None
    angles: np.ndarray = None
    history: list = field(default_factory=list)
    legal_initializations: int = 0
    plateau: bool = False

    @property
    def attempts(self):
        return len(self.history) - 1

    def consider(self, guide, result):
        xy, angles, score = result
        if score < self.score:
            self.guide, self.xy, self.angles, self.score = guide, xy, angles, float(score)


def prepare(kernel_dir, dataset="adaptec1", orientations=4):
    from benchmark_orientation_order import (
        _compute_macro_features, create_context_from_placedb, get_order_generator,
        get_placedb, gravity_entropy_order, grid_setting, load_kernels,
    )
    global decode, kernel_args, names, grid, step, adapter, oriented, check_layout
    db = get_placedb(dataset)
    _compute_macro_features(db)
    grid, step = grid_setting[dataset].values()
    names = list(db.node_info)
    indices = {name: i for i, name in enumerate(names)}
    sizes = np.array([(db.node_info[n]["x"], db.node_info[n]["y"]) for n in names])
    pins_by_macro = [[] for _ in names]
    for net, entry in enumerate(db.net_info.values()):
        for name, pin in entry["nodes"].items():
            i = indices[name]
            offset = sizes[i] / 2 + [pin["x_offset"], pin["y_offset"]]
            pins_by_macro[i].append((net, *offset))
    starts = np.cumsum([0] + [len(pins) for pins in pins_by_macro])
    pins = [pin for group in pins_by_macro for pin in group]
    nets = np.array([pin[0] for pin in pins])
    offsets = 2 * np.array([pin[1:] for pin in pins])
    assert np.array_equal(offsets, np.rint(offsets))
    adapter = SimpleNamespace(sizes=sizes, step=step, grid=grid, pins=pins_by_macro,
        net_count=len(db.net_info), data=(None, starts, nets, offsets.astype(np.int64)))
    decode, geometry, check_layout = load_kernels(
        [kernel_dir / "compiled_replay.py", kernel_dir / "compare_orientations.py"])
    oriented, footprints, offsets = geometry(adapter)
    kernel_args = footprints, starts, nets, offsets, adapter.net_count, grid, step, orientations, 0
    orders = {}
    if dataset == "adaptec2":
        from adaptec2_orderplace_rule import adaptive_cluster_entropy_order

        order = adaptive_cluster_entropy_order(db, grid, step)
        orders["adaptive_cluster_entropy"] = np.array([indices[name] for name in order], dtype=np.int64)
    for rule in ("field_potential", "gravity_entropy", "net_area_desc"):
        ctx = create_context_from_placedb(db, grid, step, build_pair_connectivity=rule != "net_area_desc")
        if rule == "gravity_entropy":
            order = gravity_entropy_order(ctx)
        elif rule == "field_potential":
            order = []
            generator = get_order_generator(rule)
            while ctx.remaining_macros:
                macro = generator.select_next(ctx)
                order.append(macro)
                ctx.remaining_macros.remove(macro)
                ctx.placed_macros[macro] = {}
        else:
            order = get_order_generator(rule).generate_order(ctx)
        orders[rule] = np.array([indices[name] for name in order], dtype=np.int64)
    decode(next(iter(orders.values())), np.zeros((len(names), 2), dtype=np.int64), *kernel_args)
    return orders


def evaluate_initial(task):
    order, guide = task
    return decode(order, guide, *kernel_args)


def initialize(name, order, seed, count, pool=None):
    guides, rng = random_inputs(seed, len(order), grid, count)
    trial = Trial(name, order, seed, rng)
    tasks = ((order, guide) for guide in guides)
    results = map(evaluate_initial, tasks) if pool is None else pool.map(evaluate_initial, tasks, chunksize=3)
    for guide, result in zip(guides, results, strict=True):
        trial.consider(guide, result)
        trial.legal_initializations += int(np.isfinite(result[2]))
    trial.history.append(trial.score)
    return trial


def advance(task):
    trial, budget, convergence = task
    if not np.isfinite(trial.score):
        return trial
    # Continue from the incumbent guide and the exact saved random state.
    while trial.attempts < budget:
        proposal = trial.guide.copy()
        a, b = trial.rng.sample(range(len(trial.order)), 2)
        proposal[[a, b]] = proposal[[b, a]]
        trial.consider(proposal, decode(trial.order, proposal, *kernel_args))
        trial.history.append(trial.score)
        n = trial.attempts
        if convergence and n >= 10000 and n % 5000 == 0:
            previous = trial.history[n - 5000]
            if (previous - trial.score) / previous < 0.005:
                trial.plateau = True
                break
    return trial


def full_evaluation(task):
    name, order, seed, init_count, limit = task
    return advance((initialize(name, order, seed, init_count), limit, True))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def report_trial(trial, root, solver, dataset="adaptec1", orientations=4, kim_lp=True):
    folder = root / f"{trial.name}_{trial.seed}"
    folder.mkdir(parents=True)
    check_layout(adapter, trial.xy, trial.angles, oriented, trial.score)
    run = dict(strategy=trial.name, orientations=orientations, evaluations=trial.attempts,
               final_hpwl=trial.score, converged=trial.plateau)
    write_json(folder / "summary.json", dict(dataset=dataset, grid=grid, step=step, runs=[run]))
    write_json(folder / "order.json", [names[i] for i in trial.order])
    write_json(folder / "best_trace.json", trial.history)
    with (folder / f"{trial.name}_{orientations}orientations.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["macro", "x", "y", "orientation_degrees"])
        writer.writerows((name, *(xy * step), angle * 90)
                         for name, xy, angle in zip(names, trial.xy, trial.angles, strict=True))
    checkpoints = {f"ea{n}": trial.history[n] for n in (0, 100, 250, 750) if n <= trial.attempts}
    result = dict(name=trial.name, seed=trial.seed, **checkpoints, **run)
    if kim_lp:
        subprocess.run([sys.executable, str(Path(__file__).with_name("refine_orientation_order.py")),
                        "--run-dir", str(folder), "--solver-source", str(solver)],
                       check=True, capture_output=True, text=True)
        lp = json.loads((folder / "kim_lp_summary.json").read_text())
        result["after_lp"] = lp["after"]
    return result


def distinct_child(order, rng, seen, wide):
    while True:
        child, mode = mutate_order(order, rng, wide)
        key = tuple(child)
        if key not in seen:
            seen.add(key)
            return child, mode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kernel-dir", type=Path, default=Path("prior-kernels"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--offspring", type=int, default=48)
    p.add_argument("--limit", type=int, default=40000)
    p.add_argument("--mode", choices=("smoke", "calibrate", "search"), default="search")
    args = p.parse_args()
    args.output.mkdir(parents=True)
    tick = perf_counter()
    orders = prepare(args.kernel_dir)
    print(f"Initialized kernels and seed rules in {perf_counter() - tick:.2f} s", flush=True)
    rng = random.Random(713)
    seen = {tuple(order) for order in orders.values()}
    bases = list(orders.items())
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        if args.mode == "smoke":
            smoke = initialize("field_potential", orders["field_potential"], 2026, 100, pool)
            assert smoke.score == 445487, smoke.score
            advance((smoke, 100, False))
            assert smoke.score == 438690, smoke.score
            advance((smoke, 750, False))
            assert smoke.score == 424618, smoke.score
            recorded = report_trial(smoke, args.output, args.kernel_dir / "kim_lp_reference.py")
            assert recorded["after_lp"] == 375570, recorded
            print("Reproduced historical initialization, EA checkpoints and Kim LP.", flush=True)
            return
        if args.mode == "calibrate":
            for base_name, order in list(bases):
                for k in range(3):
                    child, mode = distinct_child(order, rng, seen, wide=k == 2)
                    bases.append((f"{base_name}_{mode}_{k}", child))
            finals = pool.map(full_evaluation, [(name, order, 2026, 100, args.limit) for name, order in bases])
        else:
            for k in range(9):
                base_name, order = bases[k % 3]
                child, mode = distinct_child(order, rng, seen, wide=k % 3 == 2)
                bases.append((f"start{k:02d}_{base_name}_{mode}", child))
            population = []
            ranked_at_750 = {}
            with (args.output / "population.csv").open("w", newline="") as f:
                log = csv.writer(f)
                log.writerow(["candidate", "parent", "mutation", "ea100", "kept", "seconds", "valid_initializations"])
                for k in range(len(bases) + args.offspring):
                    tick = perf_counter()
                    parent, mode = "", ""
                    if k < len(bases):
                        name, order = bases[k]
                    else:
                        source = min(rng.sample(population, 3), key=lambda trial: trial.score)
                        parent = source.name
                        order, mode = distinct_child(source.order, rng, seen, wide=rng.random() < 0.2)
                        name = f"child{k-len(bases)+1:03d}"
                    trial = advance((initialize(name, order, 2026, 100, pool), 100, False))
                    kept = np.isfinite(trial.score) and (len(population) < 12 or trial.score < population[-1].score)
                    if kept:
                        population = sorted([*population, trial], key=lambda candidate: candidate.score)[:12]
                        print(f"{name} parent={parent or '-'} short score={trial.score:g} best={population[0].score:g}", flush=True)
                    log.writerow([name, parent, mode, trial.score, int(kept), perf_counter() - tick,
                                  trial.legal_initializations])
                    f.flush()
                    offspring = k + 1 - len(bases)
                    if offspring >= 0 and (offspring % 12 == 0 or offspring == args.offspring):
                        incoming = [candidate for candidate in population[:4] if candidate.name not in ranked_at_750]
                        for result in pool.map(advance, [(item, 750, False) for item in incoming]):
                            ranked_at_750[result.name] = result
                        write_json(args.output / "screen750.json", {n:t.score for n,t in ranked_at_750.items()})
            baseline = advance((initialize("field_potential", orders["field_potential"], 2026, 100, pool), 750, False))
            if baseline.score != 424618:
                raise RuntimeError(f"Historical baseline mismatch: {baseline.score}")
            winners = sorted((t for t in ranked_at_750.values() if t.name != baseline.name), key=lambda t:t.score)[:2]
            candidates = [baseline, *winners]
            write_json(args.output / "final_candidates.json", [t.name for t in candidates])
            primary = pool.map(advance, [(t, args.limit, True) for t in candidates])
            holdouts = pool.map(full_evaluation, [(t.name, t.order, seed, 100, args.limit)
                                                  for t in candidates for seed in (2027, 2028)])
            from itertools import chain
            finals = chain(primary, holdouts)
        results = []
        for trial in finals:
            result = report_trial(trial, args.output, args.kernel_dir / "kim_lp_reference.py")
            results.append(result)
            print(result, flush=True)
            write_json(args.output / "results.json", results)


if __name__ == "__main__":
    main()



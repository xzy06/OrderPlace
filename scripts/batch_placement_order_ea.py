"""Batch macro-order search and fixed-parent control, with restartable server runs."""
import argparse
import csv
import json
import multiprocessing as mp
import pickle
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np

import placement_order_ea as engine


def batches(total, size):
    for start in range(0, total, size):
        yield min(size, total - start)


def short_evaluation(task):
    name, order, budget = task
    return engine.advance((engine.initialize(name, order, 2026, 100), budget, False))


def make_child(parent, rng, seen, wide):
    return engine.distinct_child(parent, rng, seen, wide)


def atomic_write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def publish(state, root):
    atomic_write(root / "checkpoint.pkl", pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL))
    temporary = root / "population.csv.tmp"
    with temporary.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("candidate", "parent", "mutation", "short_mhpwl", "first100_mhpwl", "kept"))
        writer.writerows(state["log"])
    temporary.replace(root / "population.csv")
    summary = {name: trial.score for name, trial in state["promoted"].items()}
    atomic_write(root / "screen750.json", json.dumps(summary, indent=2).encode())


def sorted_trials(trials):
    return sorted(trials, key=lambda item: (item.score, item.name))


def promotion(pool, state):
    candidates = sorted_trials(state["pending"])
    if not candidates:
        return
    selected = candidates[:2]
    if len(candidates) > 2:
        selected.append(state["rng"].choice(candidates[2:12]))
    for trial in pool.map(engine.advance, [(trial, 750, False) for trial in selected]):
        state["promoted"][trial.name] = trial
    state["pending"].clear()


def result_task(task):
    mode, spec, limit = task
    if mode == "resume":
        return engine.advance((spec, limit, True))
    name, order, seed = spec
    return engine.full_evaluation((name, order, seed, 100, limit))


def record(pool, state, args, tasks):
    root = args.output
    futures = {pool.submit(result_task, (mode, spec, args.limit)): key
               for key, mode, spec in tasks if key not in state["finals"]}
    try:
        for future in as_completed(futures):
            trial = future.result()
            if not np.isfinite(trial.score):
                raise RuntimeError(f"No valid initialization for {trial.name} seed {trial.seed}")
            with tempfile.TemporaryDirectory(dir=root) as staging:
                result = engine.report_trial(trial, Path(staging), args.kernel_dir / "kim_lp_reference.py",
                                             args.dataset, args.orientations, args.kim_lp)
                folder = f"{trial.name}_{trial.seed}"
                dest = root / folder
                if not dest.exists():
                    (Path(staging) / folder).rename(dest)
            key = futures[future]
            state["finals"][key] = result
            publish(state, root)
            atomic_write(root / "results.json", json.dumps(list(state["finals"].values()), indent=2).encode())
            print("TERMINAL", result, flush=True)
    except BaseException:
        for future in futures:
            future.cancel()
        raise


def preflight(pool, bases, args):
    start = perf_counter()
    name, order = bases[0]
    rng = random.Random(713)
    seen = {tuple(row) for _, row in bases}
    orders = [order] + [make_child(order, rng, seen, k % 3 == 0)[0] for k in range(7)]
    tasks = [(f"probe_{k}", row, 100) for k, row in enumerate(orders)]
    serial = list(map(short_evaluation, tasks))
    serial_seconds = perf_counter() - start
    tick = perf_counter()
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as four:
        batched_four = list(four.map(short_evaluation, tasks))
    four_seconds = perf_counter() - tick
    tick = perf_counter()
    batched = list(pool.map(short_evaluation, tasks))
    parallel_seconds = perf_counter() - tick
    for a, b, c in zip(serial, batched_four, batched, strict=True):
        for other in (b, c):
            assert a.history == other.history
            assert np.array_equal(a.xy, other.xy) and np.array_equal(a.angles, other.angles)
    if args.dataset == "adaptec1" and args.orientations == 4:
        assert serial[0].history[0] == 445487
        assert serial[0].score == 438690
    result = dict(serial_seconds=serial_seconds, four_seconds=four_seconds,
                  parallel_seconds=parallel_seconds, workers=args.workers)
    if args.dataset == "adaptec2" or not args.kim_lp:
        resumed = list(pool.map(engine.advance, [(trial, 750, False) for trial in batched]))
        for checkpoint in (100, 250, 750):
            result[f"ranks{checkpoint}"] = [t.name for t in sorted(resumed, key=lambda t: t.history[checkpoint])]
        with tempfile.TemporaryDirectory(dir=args.output) as staging:
            staged = Path(staging)
            result["terminal_check"] = engine.report_trial(resumed[0], staged,
                args.kernel_dir / "kim_lp_reference.py", args.dataset, args.orientations, args.kim_lp)
            assert ("after_lp" in result["terminal_check"]) == args.kim_lp
            layout, = staged.glob(f"*/*_{args.orientations}orientations.csv")
            with layout.open() as handle:
                saved = list(csv.DictReader(handle))
            assert len(saved) == len(resumed[0].order)
            if args.orientations == 1:
                assert {row["orientation_degrees"] for row in saved} == {"0"}
            if not args.kim_lp:
                assert not list(staged.rglob("kim_lp*"))
    engine.write_json(args.output / "preflight.json", result)
    print("PREFLIGHT OK", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("adaptec1", "adaptec2"), required=True)
    parser.add_argument("--policy", choices=("ea", "direct"), default="ea")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kernel-dir", type=Path, default=Path("prior-kernels"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--offspring", type=int, default=1024)
    parser.add_argument("--short-ea", type=int, choices=(100, 250), default=100)
    parser.add_argument("--limit", type=int, default=40000)
    parser.add_argument("--orientations", type=int, choices=(1, 4), default=4)
    parser.add_argument("--no-kim-lp", action="store_false", dest="kim_lp")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "checkpoint.pkl"
    config = dict(dataset=args.dataset, policy=args.policy, offspring=args.offspring,
                  short_ea=args.short_ea, limit=args.limit)
    if args.orientations != 4 or not args.kim_lp:
        config.update(orientations=args.orientations, kim_lp=args.kim_lp)
    bases = list(engine.prepare(args.kernel_dir, args.dataset, args.orientations).items())
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        if args.preflight:
            preflight(pool, bases, args)
            return
        if checkpoint.exists():
            # Checkpoints are written by this process in the dedicated experiment directory.
            state = pickle.loads(checkpoint.read_bytes())
            if state["config"] != config:
                raise ValueError("Checkpoint settings differ from requested settings")
            print("RESUME", state["generated"], flush=True)
        else:
            rng = random.Random(713)
            seen = {tuple(order) for _, order in bases}
            initial = [(name, order, "", "") for name, order in bases]
            for k in range(24 - len(initial)):
                parent, order = bases[k % len(bases)]
                child, mode = make_child(order, rng, seen, k % 5 == 0)
                initial.append((f"initial{k+1:02d}", child, parent, mode))
            evaluated = list(pool.map(short_evaluation, [(n, o, args.short_ea) for n, o, _, _ in initial]))
            valid = [trial for trial in evaluated if np.isfinite(trial.score)]
            if len(valid) < 3 or not np.isfinite(evaluated[0].score):
                raise RuntimeError("Too few valid starting orders")
            state = dict(config=config, rng=rng, seen=seen, generated=0, population=sorted_trials(valid),
                         pending=valid.copy(), promoted={}, baseline=evaluated[0], finals={}, log=[])
            for trial, (_, _, parent, mode) in zip(evaluated, initial, strict=True):
                kept = int(np.isfinite(trial.score))
                state["log"].append([trial.name, parent, mode, trial.score, trial.history[100], kept])
            promotion(pool, state)
            publish(state, args.output)
            print("INITIALIZED", len(valid), state["baseline"].score, flush=True)
        if state["pending"] and state["generated"] % 32 == 0:
            promotion(pool, state)
            publish(state, args.output)
        for size in batches(args.offspring - state["generated"], 8):
            next_batch = []
            tick = perf_counter()
            for index in range(size):
                rng = state["rng"]
                if args.policy == "ea":
                    parent = min(rng.sample(state["population"], 3), key=lambda trial: trial.score)
                    name, order = parent.name, parent.order
                else:
                    name, order = rng.choice(bases)
                child, mode = make_child(order, rng, state["seen"], rng.random() < .2)
                next_batch.append((f"child{state['generated']+index+1:04d}", child, name, mode))
            trials = list(pool.map(short_evaluation, [(n, o, args.short_ea) for n, o, _, _ in next_batch]))
            valid = [trial for trial in trials if np.isfinite(trial.score)]
            state["population"] = sorted_trials(state["population"] + valid)[:24]
            survivors = {trial.name for trial in state["population"]}
            state["pending"].extend(valid)
            for trial, (_, _, parent, mode) in zip(trials, next_batch, strict=True):
                state["log"].append([trial.name, parent, mode, trial.score, trial.history[100],
                                     int(trial.name in survivors)])
            state["generated"] += size
            publish(state, args.output)
            print(f"BATCH {state['generated']}/{args.offspring} best={state['population'][0].score:g} "
                  f"elapsed={perf_counter()-tick:.2f}s", flush=True)
            if state["generated"] % 32 == 0 or state["generated"] == args.offspring:
                promotion(pool, state)
                publish(state, args.output)
        if state["pending"]:
            promotion(pool, state)
            publish(state, args.output)
        baseline = state["baseline"]
        if baseline.name not in state["promoted"]:
            baseline = pool.submit(engine.advance, (baseline, 750, False)).result()
            state["promoted"][baseline.name] = baseline
            publish(state, args.output)
        candidates = [state["promoted"][baseline.name]]
        candidates += [trial for trial in sorted_trials(state["promoted"].values())
                       if trial.name != baseline.name][:5]
        tasks = [(f"{trial.name}:2026", "resume", trial) for trial in candidates]
        record(pool, state, args, tasks)
        terminal_metric = "after_lp" if args.kim_lp else "final_hpwl"
        winner_names = sorted(candidates[1:],
                              key=lambda t: state["finals"][f"{t.name}:2026"][terminal_metric])[:2]
        tasks = [(f"{trial.name}:{seed}", "new", (trial.name, trial.order, seed))
                 for trial in [baseline, *winner_names] for seed in (2027, 2028, 2029)]
        record(pool, state, args, tasks)
        atomic_write(args.output / "results.json", json.dumps(list(state["finals"].values()), indent=2).encode())
        atomic_write(args.output / "complete.json", json.dumps(config, indent=2).encode())
        print("COMPLETE", len(state["finals"]), flush=True)


if __name__ == "__main__":
    main()



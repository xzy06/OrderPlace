"""Continue strong C2F layouts with different ways of leaving a search basin."""
import argparse
import csv
import json
from pathlib import Path
import pickle
import random
from time import perf_counter

import numpy as np

import learned_order_search as base
import run_local_replay_ppo as local
from run_bayes_order_c2f_refinement_ppo import SEEDS, archived_winner
from run_c2f_block_order_ppo import ROOT as PPO_ROOT
from run_single_decode_ppo import Layout, atomic_pickle, digest

ROOT = Path("result/c2f_basin_search_adaptec2")
SINGLE_ARCHIVE = Path("result/single_orientation_same_seed_long_20261204")
MODES = ("continue", "multiscale", "restart", "polish", "feedback")
EPOCH = 2000
PLATEAU_WINDOW = 6000
PLATEAU_GAIN = .005
HIGH_RIPUP = (.40, .70)
LOW_RIPUP = (.10, .40)


def read_layout(artifact, row, orientations, weights=None):
    places, = artifact.glob(f"*_{orientations}orientations.csv")
    with places.open(newline="") as stream:
        by_name = {item["macro"]: item for item in csv.DictReader(stream)}
    names = {name: i for i, name in enumerate(local.engine.names)}
    xy = np.array([[int(by_name[name][axis]) for axis in ("x", "y")] for name in names])
    angles = np.array([int(by_name[name]["orientation_degrees"]) // 90 for name in names])
    assert np.all((0 <= angles) & (angles < orientations))
    order = np.array([names[name] for name in base.read_rows(artifact / "order.json")])
    assert np.all(xy % local.engine.step == 0)
    xy //= local.engine.step
    assert np.array_equal(np.sort(order), np.arange(len(names)))
    local.engine.check_layout(local.engine.adapter, xy, angles, local.engine.oriented, row["raw"])
    if weights is None:
        weights = np.zeros(8)
    return Layout(order, weights, xy, angles, row["raw"])


def refine_grid(factor):
    from benchmark_orientation_order import load_kernels

    engine = local.engine
    _, geometry, _ = load_kernels([local.KERNEL / "compiled_replay.py",
                                   local.KERNEL / "compare_orientations.py"])
    assert engine.step % factor == 0
    engine.step //= factor
    engine.grid *= factor
    engine.adapter.step = engine.step
    engine.adapter.grid = engine.grid
    oriented, footprints, offsets = geometry(engine.adapter)
    _, starts, nets, _, count, _, _, orientations, mode = engine.kernel_args
    engine.oriented = oriented
    engine.kernel_args = (footprints, starts, nets, offsets, count, engine.grid,
                          engine.step, orientations, mode)


def starting_point(seed, previous, dataset, orientations):
    if orientations == 1:
        archive = base.read_rows(SINGLE_ARCHIVE / dataset / "results.json")
        candidates = [dict(source=row["cohort"], artifact=row["artifact"],
                           raw=row["before_lp_same_seed"], lp=row["long_same_seed"],
                           inner_seed=row["inner_seed"], short_trial=row["short_trial"])
                      for row in archive if row["seed"] == seed]
    else:
        reference, _, _ = archived_winner(seed)
        candidates = [dict(source="fixed", artifact=reference["artifact"],
                           raw=reference["before_lp"], lp=reference["long_lp"])]
        for path in (PPO_ROOT / f"seed{seed}").glob("*/result.json"):
            row = base.read_rows(path)
            candidates.append(dict(source=path.parent.name, artifact=str(path.parent / f"best_{seed}"),
                                   raw=row["final_hpwl"], lp=row["after_lp"]))
    if previous is not None:
        for path in (previous / f"seed{seed}").glob("*/result.json"):
            row = base.read_rows(path)
            candidates.append(row["best"])
    eligible = []
    for candidate in candidates:
        summary = base.read_rows(Path(candidate["artifact"]) / "summary.json")
        if (summary["dataset"] == dataset and summary["runs"][0]["orientations"] == orientations
                and summary["step"] % local.engine.step == 0):
            eligible.append(candidate)
    winner = min(eligible, key=lambda row: row["lp"])
    return read_layout(Path(winner["artifact"]), winner, orientations), winner


def proposal(parent, order, selected):
    guided = Layout(order, parent.weights, parent.xy, parent.angles, parent.score)
    xy, angles, score = local.replay((guided, selected))
    if np.isfinite(score) and local.engine.kernel_args[-2] == 1:
        assert not np.any(angles)
    return Layout(order, parent.weights, xy, angles, score)


def sample_subset(layout, rng, mode, cooling, neighbors):
    n = len(layout.order)
    if mode == "continue":
        fraction = rng.uniform(.10, .40)
    elif mode in ("polish", "feedback"):
        low, high = rng.choices([(.015, .07), (.06, .16), (.14, .25)], [5, 4, 1])[0]
        fraction = rng.uniform(low, high)
    elif mode == "restart" and cooling < 500:
        fraction = rng.uniform(.15, .45)
    else:
        low, high = rng.choices([(.02, .12), (.10, .40), (.35, .65)], [4, 5, 1])[0]
        fraction = rng.uniform(low, high)
    count = max(1, int(n * fraction))
    if mode != "continue" and rng.random() < .30:
        center = rng.randrange(n)
        if cooling % 2:
            return local.neighborhood(center, count, layout.xy, neighbors, local.engine.grid)
        distance = np.abs(layout.xy - layout.xy[center]).sum(axis=1)
        return np.argsort(distance, kind="stable")[:count]
    return np.array(rng.sample(range(n), count))


def escape(parent, rng, neighbors):
    """Try several larger rearrangements and keep a distinct, recoverable one."""
    n = len(parent.order)
    candidates = []
    for index in range(16):
        count = int(n * rng.uniform(.32, .65))
        if index % 2:
            selected = np.array(rng.sample(range(n), count))
        else:
            center = rng.randrange(n)
            selected = local.neighborhood(center, count, parent.xy, neighbors, local.engine.grid)
        order = parent.order.copy()
        if index % 4 in (2, 3):
            slots = np.flatnonzero(np.isin(order, selected))
            span = min(len(slots), max(2, len(slots) // 4))
            slots = np.array(rng.sample(slots.tolist(), span))
            order[slots] = rng.sample(order[slots].tolist(), span)
        child = proposal(parent, order, selected)
        if np.isfinite(child.score) and child.score < 1.045 * parent.score:
            moved = np.count_nonzero(np.any(child.xy != parent.xy, axis=1) | (child.angles != parent.angles))
            if moved >= max(2, n // 20):
                candidates.append(child)
    return min(candidates, key=lambda item: item.score, default=parent)


def project_lp(anchor, parent):
    """Project a compacted layout onto the grid, preserving its LP separation graph."""
    engine = local.engine
    names = {name: i for i, name in enumerate(engine.names)}
    with (Path(anchor["artifact"]) / "kim_lp_layout.csv").open(newline="") as stream:
        points = np.empty_like(parent.xy, dtype=float)
        for row in csv.DictReader(stream):
            i = names[row["macro"]]
            assert int(row["orientation_degrees"]) == parent.angles[i] * 90
            points[i] = [float(row["x"]), float(row["y"])]
    targets = np.rint(points / engine.step).astype(np.int64)
    macros = np.arange(len(parent.order))
    sizes = engine.oriented[parent.angles, macros]
    footprint = engine.kernel_args[0][parent.angles, macros]
    left, right = np.tril_indices(len(macros), -1)
    delta = (parent.xy[left] - parent.xy[right]) * engine.step
    clearance = np.column_stack((delta[:, 0] - sizes[right, 0], -delta[:, 0] - sizes[left, 0],
                                 delta[:, 1] - sizes[right, 1], -delta[:, 1] - sizes[left, 1]))
    direction = clearance.argmax(axis=1)
    first = np.where(direction % 2 == 0, right, left)
    second = np.where(direction % 2 == 0, left, right)
    assert (clearance.max(axis=1) >= 0).all()
    projected = np.empty_like(parent.xy)
    for axis in range(2):
        mask = direction // 2 == axis
        src, dst = first[mask], second[mask]
        rank = np.argsort(parent.xy[:, axis], kind="stable")
        upper = engine.grid - footprint[:, axis]
        for i in rank[::-1]:
            successors = dst[src == i]
            if successors.size:
                upper[i] = min(upper[i], upper[successors].min() - footprint[i, axis])
        lower = np.zeros(len(macros), dtype=np.int64)
        for i in rank:
            assert lower[i] <= upper[i]
            projected[i, axis] = np.clip(targets[i, axis], lower[i], upper[i])
            successors = dst[src == i]
            lower[successors] = np.maximum(lower[successors], projected[i, axis] + footprint[i, axis])
        assert (projected[dst, axis] - projected[src, axis] >= footprint[src, axis]).all()
    coords = 2 * engine.step * projected[local.OWNERS]
    coords += engine.kernel_args[3][parent.angles[local.OWNERS], local.PIN_IDS]
    low = np.full((local.NET_COUNT, 2), np.inf)
    high = np.full((local.NET_COUNT, 2), -np.inf)
    np.minimum.at(low, local.NETS, coords)
    np.maximum.at(high, local.NETS, coords)
    raw = float((high - low).sum() / 2)
    engine.check_layout(engine.adapter, projected, parent.angles, engine.oriented, raw)
    return Layout(parent.order, parent.weights, projected, parent.angles, raw)


def evaluate_lp(layout, args, output, label, history):
    seed = args.seed
    result = local.score_snapshot(layout, seed, output, history, label,
                                  dataset=args.dataset, orientations=args.orientations)
    return dict(source=label, artifact=str(output / f"{label}_{seed}"),
                raw=layout.score, lp=result["after_lp"], evaluations=len(history) - 1)


def search(args):
    variant = args.mode if args.grid_factor == 1 else f"{args.mode}_grid{args.grid_factor}"
    output = args.output / f"seed{args.seed}" / variant
    output.mkdir(parents=True, exist_ok=True)
    finished = output / "result.json"
    if finished.exists():
        return
    checkpoint = output / "state.pkl"
    if checkpoint.exists():
        state = pickle.loads(checkpoint.read_bytes())
    else:
        layout, anchor = starting_point(args.seed, args.previous, args.dataset, args.orientations)
        state = dict(anchor=anchor, current=layout, history=[layout.score], elites=[(anchor, layout)],
                     rng=random.Random(f"c2f-basins:{args.seed}"), escapes=0, incumbent=anchor["lp"],
                     best_raw=layout.score, rounds=[])
        atomic_pickle(checkpoint, state)
    neighbors = local.CONNECTIONS
    print("START", args.seed, args.mode, state["anchor"], flush=True)
    started = perf_counter()
    stop = "budget"
    for begin in range(len(state["history"]) - 1, args.budget, EPOCH):
        rng = state["rng"]
        current = state["current"]
        if args.mode == "restart":
            elites = state["elites"]
            parent = elites[(begin // EPOCH) % len(elites)][1]
            current = escape(parent, rng, neighbors)
            state["escapes"] += int(current is not parent)
            state["best_raw"] = min(state["best_raw"], current.score)
            state["history"].extend([state["best_raw"]] * 16)
        if args.mode == "feedback":
            lp_entry, lp_parent = state["elites"][0]
            if state.get("feedback_parent") != lp_entry["artifact"]:
                current = project_lp(lp_entry, lp_parent)
                state["feedback_parent"] = lp_entry["artifact"]
                state["projections"] = state.get("projections", 0) + 1
                state["best_raw"] = min(state["best_raw"], current.score)
                print("PROJECT", begin, lp_entry["lp"], lp_parent.score, current.score, flush=True)
        candidate_history = [current.score] * (len(state["history"]) - begin)
        end = begin + EPOCH
        for evaluation in range(len(state["history"]) - 1, end):
            selected = sample_subset(current, rng, args.mode, evaluation - begin, neighbors)
            child = proposal(current, current.order, selected)
            if child.score < current.score:
                current = child
                state["best_raw"] = min(state["best_raw"], child.score)
            state["history"].append(state["best_raw"])
            candidate_history.append(current.score)
        state["current"] = current
        key = digest(current.xy, current.angles)
        same = next((entry for entry, layout in state["elites"] if digest(layout.xy, layout.angles) == key), None)
        row = (same if same is not None else
               evaluate_lp(current, args, output, f"eval_{end}", candidate_history))
        if same is None:
            row["evaluations"] = end
        if same is None:
            state["elites"].append((row, current))
            state["elites"].sort(key=lambda item: item[0]["lp"])
            del state["elites"][3:]
        state["incumbent"] = min(state["incumbent"], row["lp"])
        entry = dict(evaluations=end, raw=current.score, lp=row["lp"], best_lp=state["incumbent"],
                     escapes=state["escapes"], projections=state.get("projections", 0),
                     elapsed=round(perf_counter() - started, 2))
        state["rounds"].append(entry)
        atomic_pickle(checkpoint, state)
        base.write_json(output / "progress.json", entry)
        print("EPOCH", json.dumps(entry), flush=True)
        if args.converge and end >= PLATEAU_WINDOW:
            before = (state["rounds"][-PLATEAU_WINDOW // EPOCH - 1]["best_lp"]
                      if end > PLATEAU_WINDOW else state["anchor"]["lp"])
            gain = (before - state["incumbent"]) / before
            if gain < PLATEAU_GAIN:
                stop = "converged"
                break
    best = state["elites"][0][0]
    report = dict(seed=args.seed, mode=args.mode, grid=local.engine.grid, budget=args.budget,
                  dataset=args.dataset, orientations=args.orientations,
                  anchor=state["anchor"], best=best, stop_reason=stop,
                  evaluations=state["rounds"][-1]["evaluations"],
                  rounds=state["rounds"], escapes=state["escapes"])
    base.write_json(finished, report)
    print("FINAL", json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--budget", type=int, default=12000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dataset", choices=("adaptec1", "adaptec2"), default="adaptec2")
    parser.add_argument("--orientations", type=int, choices=(1, 4), default=4)
    parser.add_argument("--previous", type=Path, help="Use successful endpoints from an earlier round.")
    parser.add_argument("--grid-factor", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--converge", action="store_true", help="Stop below 0.5% gain over 6000 replays.")
    args = parser.parse_args()
    if args.budget < EPOCH or args.budget % EPOCH:
        parser.error(f"--budget must be a positive multiple of {EPOCH}")
    if args.dataset == "adaptec1" and args.orientations == 4:
        parser.error("This runner has no adaptec1 four-orientation archive.")
    if args.output is None:
        args.output = ROOT if args.orientations == 4 else Path("result/c2f_single") / args.dataset
    local.prepare_runtime(args.dataset, args.orientations)
    if args.grid_factor != 1:
        refine_grid(args.grid_factor)
    search(args)


if __name__ == "__main__":
    main()

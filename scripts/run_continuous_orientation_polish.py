"""Alternate legal orientation descent and LP on continuous macro placements."""
import argparse
import csv
from pathlib import Path
import random

import numpy as np

import learned_order_search as base
import run_local_replay_ppo as local
from refine_orientation_order import prepare_refiner
from run_bayes_order_c2f_refinement_ppo import SEEDS

ROOT = Path("result/c2f_continuous_orientation_adaptec2")


def candidates(root, seed):
    for path in (root / f"seed{seed}").glob("*/result.json"):
        yield base.read_rows(path)["best"]


def axis_plan(points, bounds, pins, axis, macro, incident, extent):
    """Find the best legal one-axis translation under the exact incident-net HPWL."""
    other = 1 - axis
    extent_macro = bounds[macro, axis] - points[macro, axis]
    upper = extent - extent_macro
    cross = ((points[:, other] < bounds[macro, other])
             & (points[macro, other] < bounds[:, other]))
    cross[macro] = False
    forbidden_start = points[cross, axis] - extent_macro
    forbidden_end = bounds[cross, axis]
    low, high, offset_low, offset_high = [], [], [], []
    for own, others in incident[macro]:
        others_axis = pins[others, axis]
        relative = pins[own, axis] - points[macro, axis]
        low.append(others_axis.min())
        high.append(others_axis.max())
        offset_low.append(relative.min())
        offset_high.append(relative.max())
    if not low:
        return points[macro, axis], 0.0
    low, high, offset_low, offset_high = map(np.asarray, (low, high, offset_low, offset_high))
    turning_points = np.sort(np.r_[low - offset_low, high - offset_high])
    optimum = turning_points[len(low) - 1]
    tested = np.unique(np.r_[points[macro, axis], 0, upper, np.clip(optimum, 0, upper),
                             forbidden_start, forbidden_end])
    tested = tested[(tested >= 0) & (tested <= upper)]
    blocked = ((forbidden_start < tested[:, None]) & (tested[:, None] < forbidden_end)).any(axis=1)
    legal = tested[~blocked]
    cost = (np.maximum(high, legal[:, None] + offset_high)
            - np.minimum(low, legal[:, None] + offset_low)).sum(axis=1)
    current = int(np.flatnonzero(legal == points[macro, axis])[0])
    choice = int(cost.argmin())
    if cost[choice] < cost[current]:
        return legal[choice], float(cost[current] - cost[choice])
    return points[macro, axis], 0.0


def search(args):
    previous = min((r for root in args.previous for r in candidates(root, args.seed)),
                   key=lambda row: row["lp"])
    engine = local.engine
    extent = engine.grid * engine.step
    owners, nets = local.OWNERS, local.NETS
    offsets = engine.kernel_args[3] / 2
    sizes = engine.oriented
    starts = engine.kernel_args[1]
    source = Path(previous["artifact"]) / "kim_lp_layout.csv"
    with source.open(newline="") as stream:
        rows = {row["macro"]: row for row in csv.DictReader(stream)}
    points = np.array([[float(rows[name][axis]) for axis in ("x", "y")] for name in engine.names])
    angles = np.array([int(rows[name]["orientation_degrees"]) // 90 for name in engine.names])
    assert np.all((0 <= angles) & (angles < args.orientations))
    n = len(angles)
    macro_ids = np.arange(n)
    pin_ids = np.arange(len(owners))
    incident = [[] for _ in range(len(engine.names))]
    if args.axis_moves:
        for net in range(local.NET_COUNT):
            connected = np.flatnonzero(nets == net)
            pin_macros = owners[connected]
            for macro in np.unique(pin_macros):
                mask = pin_macros == macro
                if not mask.all():
                    incident[macro].append((connected[mask], connected[~mask]))
    refine = prepare_refiner(args.dataset, engine.names, extent, local.KERNEL / "kim_lp_reference.py")

    def score(pins):
        low = np.full((local.NET_COUNT, 2), np.inf)
        high = np.full((local.NET_COUNT, 2), -np.inf)
        np.minimum.at(low, nets, pins)
        np.maximum.at(high, nets, pins)
        return float((high - low).sum())

    value = score(points[owners] + offsets[angles[owners], pin_ids])
    assert value == previous["lp"], (value, previous["lp"])
    rng = random.Random(args.seed)
    directory = args.output / f"seed{args.seed}"
    directory.mkdir(parents=True, exist_ok=True)
    result_file = directory / "result.json"
    if result_file.exists():
        return
    print("START", args.seed, previous, flush=True)
    totals = []
    trials, changes, translations = 0, 0, 0
    for round_index in range(1, args.rounds + 1):
        start = value
        pins = points[owners] + offsets[angles[owners], pin_ids]
        bounds = points + sizes[angles, macro_ids]
        rotation_order = rng.sample(range(n), n) if args.orientations == 4 else ()
        for macro in rotation_order:
            current = angles[macro]
            best_angle = current
            connected = slice(starts[macro], starts[macro + 1])
            for angle in rng.sample(range(4), 4):
                if angle == current:
                    continue
                trials += 1
                bound = points[macro] + sizes[angle, macro]
                if (bound > extent).any():
                    continue
                overlap = ((points < bound) & (points[macro] < bounds)).all(axis=1)
                overlap[macro] = False
                if overlap.any():
                    continue
                pins[connected] = points[macro] + offsets[angle, connected]
                candidate = score(pins)
                if candidate < value:
                    value, best_angle = candidate, angle
            pins[connected] = points[macro] + offsets[best_angle, connected]
            if best_angle != current:
                angles[macro] = best_angle
                bounds[macro] = points[macro] + sizes[best_angle, macro]
                changes += 1
        assert value == score(pins)
        after_orientations = value
        if args.axis_moves:
            for macro in rng.sample(range(n), n):
                for axis in rng.sample(range(2), 2):
                    position, gain = axis_plan(points, bounds, pins, axis, macro, incident, extent)
                    if gain:
                        delta = position - points[macro, axis]
                        points[macro, axis] = position
                        bounds[macro, axis] += delta
                        pins[starts[macro]:starts[macro + 1], axis] += delta
                        value -= gain
                        translations += 1
            assert value == score(pins)
        after_moves = value
        points, lp = refine(points, angles, value)
        value = lp["after"]
        metrics = dict(round=round_index, start=start, after_orientations=after_orientations,
                       after_moves=after_moves, after=value, angle_trials=trials,
                       angle_changes=changes, translations=translations, lp=lp)
        totals.append(metrics)
        base.write_json(directory / "progress.json", metrics)
        print("ROUND", metrics, flush=True)
        if value == start:
            break
    with (directory / "kim_lp_layout.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["macro", "x", "y", "orientation_degrees"])
        writer.writerows((name, *point, angle * 90)
                         for name, point, angle in zip(engine.names, points, angles, strict=True))
    base.write_json(result_file, dict(seed=args.seed, dataset=args.dataset, orientations=args.orientations,
                                     baseline=previous, after=value, rounds=totals,
                                     stopped_no_gain=totals[-1]["start"] == value))
    print("FINAL", args.seed, value, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--previous", type=Path, nargs="+", required=True)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--axis-moves", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dataset", choices=("adaptec1", "adaptec2"), default="adaptec2")
    parser.add_argument("--orientations", type=int, choices=(1, 4), default=4)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.orientations == 1 and not args.axis_moves:
        parser.error("Single-orientation continuous refinement requires --axis-moves.")
    if args.output is None:
        args.output = ROOT if args.orientations == 4 and args.dataset == "adaptec2" else (
            Path("result/c2f_continuous") / args.dataset / f"{args.orientations}orientation")
    local.prepare_runtime(args.dataset, args.orientations)
    search(args)


if __name__ == "__main__":
    main()

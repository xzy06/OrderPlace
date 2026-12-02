"""Time the existing four-orientation decoder with two OrderPlace sequences."""
import argparse
import ast
import csv
import json
from itertools import count
from pathlib import Path
import random
from statistics import mean, median
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import grid_setting
from evaluate_unified import get_placedb
from greedy_placer_unified import greedy_placer_unified
from order_generator import create_context_from_placedb, get_order_generator
from reproduce_gravity_entropy import gravity_entropy_order
from utils import _compute_macro_features


RULES = (
    "net_area_desc", "gravity_entropy", "field_potential", "hamiltonian",
    "aspect_priority", "pin_spread_priority", "legal_space_priority",
)


def select_by_space(order, used, first, integral, footprints, grid, candidates):
    """Rerank a few pending macros by the fraction of sampled slots still legal."""
    best_slot, best_priority = first, -np.inf
    rank = 0
    for slot in range(first, len(order)):
        i = order[slot]
        if used[i]:
            continue
        valid = 0
        total = 0
        for angle in range(2):
            w, h = footprints[angle,i]
            for x in range(0, grid-w+1, 12):
                for y in range(0, grid-h+1, 12):
                    total += 1
                    overlap = integral[x+w,y+h]-integral[x,y+h]-integral[x+w,y]+integral[x,y]
                    valid += overlap == 0
        priority = (1.0-valid/total) - 0.035*rank
        if priority > best_priority:
            best_slot, best_priority = slot,priority
        rank += 1
        if rank == candidates:
            break
    return best_slot


def load_kernels(sources):
    functions = {"place", "decode", "geometry", "check_layout"}
    selected = []
    for path in sources:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        selected.extend(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in functions)
    assert {node.name for node in selected} == functions and len(selected) == len(functions)
    from numba import njit
    # Compile the unchanged kernels from the previous four-orientation experiment.
    for node in selected:
        if node.decorator_list:
            node.decorator_list = [ast.Name(id="njit", ctx=ast.Load())]
    kernel = next(node for node in selected if node.name == "decode")
    kernel.args.args.append(ast.arg(arg="space_candidates"))
    setup = ast.parse("used = np.zeros(len(order), dtype=np.bool_)\nfirst = 0").body
    loop = next(node for node in kernel.body if isinstance(node, ast.For))
    loop_index = kernel.body.index(loop)
    kernel.body[loop_index:loop_index] = setup
    loop.target = ast.Name(id="placement_index", ctx=ast.Store())
    loop.iter = ast.parse("range(len(order))",mode="eval").body
    update = ast.parse("""
        if space_candidates:
            while used[order[first]]:
                first += 1
            slot = select_by_space(order, used, first, integral, footprints, grid, space_candidates)
            i = order[slot]
            used[i] = True
        else:
            i = order[placement_index]
    """.replace("\n        ","\n")).body
    loop.body[1:1] = update
    namespace = {"np": np, "njit": njit, "select_by_space": njit(select_by_space)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])), "orientation_kernels", "exec"), namespace)
    return (namespace[name] for name in ("decode", "geometry", "check_layout"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--long", action="store_true", help="Run four orientations until the established plateau.")
    parser.add_argument("--strategy", choices=RULES)
    parser.add_argument("--dataset", choices=("adaptec1","adaptec2"), default="adaptec1")
    parser.add_argument("--orientations", type=int, choices=(1,4))
    parser.add_argument("--screen", action="store_true", help="Run paired four-orientation screening.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--screen-ea", type=int, default=750)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    decode, geometry, check_layout = load_kernels([
        args.source_dir / "compiled_replay.py", args.source_dir / "compare_orientations.py"
    ])
    db = get_placedb(args.dataset)
    _compute_macro_features(db)
    grid, step = grid_setting[args.dataset].values()
    names = list(db.node_info)
    indices = {name: i for i, name in enumerate(names)}
    sizes = np.array([(db.node_info[n]["x"], db.node_info[n]["y"]) for n in names], dtype=np.int64)
    per_macro = [[] for name in names]
    for net, entry in enumerate(db.net_info.values()):
        for name, pin in entry["nodes"].items():
            i = indices[name]
            x, y = sizes[i] / 2 + [pin["x_offset"], pin["y_offset"]]
            per_macro[i].append((net, x, y))
    starts = np.cumsum([0] + [len(pins) for pins in per_macro], dtype=np.int64)
    pins = [pin for group in per_macro for pin in group]
    nets = np.array([pin[0] for pin in pins], dtype=np.int64)
    doubled = 2 * np.array([pin[1:] for pin in pins])
    assert np.array_equal(doubled, np.rint(doubled))
    adapter = SimpleNamespace(
        sizes=sizes, step=step, grid=grid, pins=per_macro, net_count=len(db.net_info),
        data=(None, starts, nets, doubled.astype(np.int64)),
    )
    oriented, footprints, offsets = geometry(adapter)
    kernel_args = (footprints, starts, nets, offsets, adapter.net_count, grid, step)
    fixed = get_order_generator("net_area_desc")
    ordering = {}
    gravity_sequence = None
    for key in RULES:
        if key not in {"net_area_desc", args.strategy} and not (key == "gravity_entropy" and args.strategy in (None,"legal_space_priority")):
            continue
        start = perf_counter()
        ctx = create_context_from_placedb(db, grid, step, build_pair_connectivity=key in {
            "gravity_entropy", "field_potential", "hamiltonian"
        })
        if key == "gravity_entropy":
            gravity_sequence = sequence = gravity_entropy_order(ctx)
        elif key in {"field_potential", "hamiltonian"}:
            generator = get_order_generator(key)
            # In the public implementation the returned priorities only depend
            # on the placed set, even where SpringPotential reads a centroid.
            sequence = []
            while ctx.remaining_macros:
                chosen = generator.select_next(ctx)
                sequence.append(chosen)
                ctx.remaining_macros.remove(chosen)
                ctx.placed_macros[chosen] = {}
        elif key == "legal_space_priority":
            sequence = gravity_sequence
        elif key in {"aspect_priority", "pin_spread_priority"}:
            if key == "aspect_priority":
                signal = np.log2(sizes.max(axis=1)/sizes.min(axis=1))
            else:
                signal = np.zeros(len(names))
                for i, group in enumerate(per_macro):
                    if group:
                        offsets_from_center = np.array([pin[1:] for pin in group])-sizes[i]/2
                        scale = np.linalg.norm(sizes[i]/2)
                        signal[i] = np.sqrt(np.mean(np.sum(offsets_from_center**2, axis=1)))/scale
            priority = np.sqrt(sizes.prod(axis=1)*np.diff(starts))*(1+0.45*signal)
            sequence = sorted(names,key=lambda name:(-priority[indices[name]],name))
        else:
            sequence = fixed.generate_order(ctx)
        ordering[key] = (np.array([indices[n] for n in sequence]), perf_counter() - start)

    init_rounds, seed = (100 if args.long or args.screen else 10), args.seed
    window, improvement_threshold = 5000, 0.005
    rng = random.Random(seed)
    guides = [np.array([(rng.randrange(grid),rng.randrange(grid)) for _ in names]) for _ in range(init_rounds)]
    swap_state = rng.getstate()
    order = ordering["net_area_desc"][0]
    guide = guides[0]
    # Warm up Numba before recording evaluations, then compare N orientation against OrderPlace.
    warm_start = perf_counter()
    xy, angle, score = decode(order, guide, *kernel_args, 1, 0)
    warmup = perf_counter() - warm_start
    record = {name: {"loc_x": int(x), "loc_y": int(y)} for name,(x,y) in zip(names,guide)}
    placed, expected, used_order = greedy_placer_unified(db, grid, step, record, fixed)
    assert score == expected and used_order == [names[i] for i in order]
    assert np.array_equal(xy, [[placed[n]["loc_x"],placed[n]["loc_y"]] for n in names])

    summaries = []
    with (args.output/"trace.csv").open("w", newline="") as handle:
        rows = csv.writer(handle)
        rows.writerow(["strategy","orientations","stage","evaluation","candidate_hpwl","best_hpwl","seconds"])
        angle_counts = (args.orientations,) if args.orientations else ((4,) if args.long or args.screen else (1,4))
        for angle_count in angle_counts:
            for key,(order, order_seconds) in ordering.items():
                if args.strategy and key != args.strategy:
                    continue
                rng.setstate(swap_state)
                best_score = np.inf
                init_best = None
                samples = []
                valid = 0
                history = []
                checks = []
                candidates = 8 if key == "legal_space_priority" else 0
                evaluations = count() if args.long else range(init_rounds + (args.screen_ea if args.screen else 40))
                for k in evaluations:
                    if k < init_rounds:
                        proposed = guides[k]
                    else:
                        if k == init_rounds:
                            init_best = best_score
                            history.append(best_score)
                            print(f"{key}: best after {init_rounds} initial evaluations = {init_best}", flush=True)
                        if not np.isfinite(best_score):
                            raise RuntimeError(f"{key}: all initialization decodes failed")
                        proposed = best_guide.copy()
                        a,b = rng.sample(range(len(names)), 2)
                        proposed[[a,b]] = proposed[[b,a]]
                    start = perf_counter()
                    xy, angle, score = decode(order, proposed, *kernel_args, angle_count, candidates)
                    seconds = perf_counter()-start
                    valid += int(np.isfinite(score))
                    if score < best_score:
                        best_guide, best_score, best_xy, best_angle = proposed, score, xy, angle
                    if k >= init_rounds:
                        samples.append(seconds)
                    rows.writerow([key,angle_count,"init" if k<init_rounds else "ea",k+1,score,best_score,seconds])
                    if k >= init_rounds:
                        history.append(best_score)
                        ea_count = k - init_rounds + 1
                        if args.long and ea_count % 500 == 0:
                            handle.flush()
                            print(f"{key}: EA {ea_count}, best {best_score}", flush=True)
                        if args.long and ea_count >= 2*window and ea_count % window == 0:
                            before = history[ea_count-window]
                            gain = (before-best_score)/before
                            checks.append(dict(evaluations=ea_count, best_hpwl=best_score, gain=gain))
                            print(f"{key}: last {window} improvement {gain:.4%}", flush=True)
                            if gain < improvement_threshold:
                                break
                check_layout(adapter, best_xy, best_angle, oriented, best_score)
                output_name = f"{key}_{angle_count}orientations.csv"
                with (args.output/output_name).open("w", newline="") as result:
                    writer=csv.writer(result)
                    writer.writerow(["macro","x","y","orientation_degrees"])
                    writer.writerows([name,int(x*step),int(y*step),int(a*90)] for name,(x,y),a in zip(names,best_xy,best_angle))
                summary = dict(strategy=key, orientations=angle_count, legal_decodes=valid, initialization_best=init_best,
                               final_hpwl=best_score, order_seconds=order_seconds, ea_mean_ms=1000*mean(samples),
                               ea_median_ms=1000*median(samples), ea_seconds=sum(samples),
                               evaluations=len(samples), plateau_checks=checks, space_candidates=candidates)
                summaries.append(summary)
                print(json.dumps(summary),flush=True)
    (args.output/"summary.json").write_text(json.dumps(dict(dataset=args.dataset,grid=grid,step=step,seed=seed,macros=len(names),
        initializations=init_rounds,swaps=summaries[0]["evaluations"],
        plateau_window=window if args.long else None, plateau_threshold=improvement_threshold if args.long else None,
        jit_warmup_seconds=warmup,runs=summaries),indent=2)+"\n")


if __name__ == "__main__":
    main()

"""Refine a saved macro-placement endpoint with the existing Kim LP."""
import argparse
import ast
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from benchmark_orientation_order import get_placedb


def remove_transitive_separations(axis_positions, first, second):
    """Retain the cover edges. Each edge requires the source macro's extent."""
    order = np.argsort(axis_positions, kind="stable").tolist()
    rank = {node: i for i, node in enumerate(order)}
    outgoing = [[] for _ in order]
    for source, destination in zip(first.tolist(), second.tolist(), strict=True):
        outgoing[source].append(destination)

    reachable = [0] * len(order)
    kept_first, kept_second = [], []
    for source in reversed(order):
        covered = 0
        for destination in sorted(outgoing[source], key=rank.__getitem__):
            bit = 1 << destination
            if covered & bit:
                continue
            kept_first.append(source)
            kept_second.append(destination)
            covered |= bit | reachable[destination]
        reachable[source] = covered
    return np.asarray(kept_first, dtype=first.dtype), np.asarray(kept_second, dtype=second.dtype)


def linprog_ipm(*args, **kwargs):
    kwargs["method"] = "highs-ipm"
    return linprog(*args, **kwargs)


def prepare_refiner(dataset, macro_names, extent, solver_source):
    """Load benchmark and solver data once for repeated placements."""
    db = get_placedb(dataset)
    assert len(macro_names) == len(set(macro_names)) == len(db.node_info)
    original_sizes = np.array([[db.node_info[m][axis] for axis in ("x","y")] for m in macro_names])
    macro_id = {name: i for i,name in enumerate(macro_names)}
    owners, nets, pin_offsets = [], [], []
    for net, entry in enumerate(db.net_info.values()):
        for name,pin in entry["nodes"].items():
            i = macro_id[name]
            x,y = pin["x_offset"],pin["y_offset"]
            owners.append(i)
            nets.append(net)
            pin_offsets.append(((x,y),(-y,x),(-x,-y),(y,-x)))
    owners, nets, pin_offsets = np.array(owners), np.array(nets), np.array(pin_offsets)
    pin_indices = np.arange(len(owners))
    net_count = len(db.net_info)
    # Doubled coordinates preserve half-unit optima on adaptec2.
    scale = 2 if dataset == "adaptec2" else 1
    source = ast.parse(solver_source.read_text(encoding="utf-8-sig"))
    funcs = [node for node in source.body if isinstance(node,ast.FunctionDef) and node.name in {"separations","solve_axis"}]
    assert len(funcs) == 2
    namespace = {"np":np,"linprog":linprog_ipm,"coo_matrix":coo_matrix}
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(solver_source),"exec"),namespace)

    def hpwl(points, offsets):
        low = np.full((net_count,2), np.inf)
        high = np.full((net_count,2), -np.inf)
        pins = points[owners]+offsets
        np.minimum.at(low,nets,pins)
        np.maximum.at(high,nets,pins)
        return float((high-low).sum())

    def refine(xy, angles, expected_hpwl):
        sizes = original_sizes.copy()
        rotated = angles % 2 != 0
        sizes[rotated] = sizes[rotated, ::-1]
        offsets = sizes[owners]/2 + pin_offsets[pin_indices, angles[owners]]
        before = hpwl(xy, offsets)
        assert before == expected_hpwl
        start = perf_counter()
        axis, first, second = namespace["separations"](xy, sizes)
        result, objective, retained_edges = [], 0.0, 0
        for dim in (0,1):
            mask = axis == dim
            reduced_first, reduced_second = remove_transitive_separations(xy[:,dim], first[mask], second[mask])
            retained_edges += len(reduced_first)
            coords, cost = namespace["solve_axis"](xy*scale, sizes*scale, dim, reduced_first, reduced_second,
                owners, nets, offsets[:,dim]*scale, net_count, extent*scale, None)
            result.append(coords/scale)
            objective += cost/scale
        output = np.column_stack(result)
        after = hpwl(output, offsets)
        assert (output>=0).all() and (output+sizes<=extent).all()
        assert (output[second,axis]-output[first,axis]>=sizes[first,axis]).all()
        assert abs(objective-after)<1e-6 and after<=before
        return output, dict(before=before, after=after, decrease_pct=100*(1-after/before),
                            seconds=perf_counter()-start, solver="highs-ipm",
                            separation_edges=len(first), retained_edges=retained_edges)

    return refine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--solver-source", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.run_dir/"summary.json").read_text())
    run, = summary["runs"]
    orientations = run["orientations"]
    if orientations not in (1, 4):
        raise ValueError(f"Unsupported orientation count: {orientations}")
    with (args.run_dir/f'{run["strategy"]}_{orientations}orientations.csv').open(newline="") as f:
        rows = list(csv.DictReader(f))
    dataset = summary.get("dataset", "adaptec1")
    xy = np.array([[int(row["x"]), int(row["y"])] for row in rows], dtype=np.int64)
    angles = np.array([int(row["orientation_degrees"])//90 for row in rows])
    refine = prepare_refiner(dataset, [row["macro"] for row in rows], summary["grid"]*summary["step"],
                             args.solver_source)
    output, metrics = refine(xy, angles, run["final_hpwl"])
    with (args.run_dir/"kim_lp_layout.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(dict(row,x=f"{x:g}",y=f"{y:g}") for row,(x,y) in zip(rows,output,strict=True))
    result = dict(strategy=run["strategy"], evaluations=run["evaluations"], **metrics)
    (args.run_dir/"kim_lp_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()

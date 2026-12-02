"""Replay the adaptec1 gravity_entropy rule from OrderPlace equations 11-13."""
import argparse
import json
from math import log1p, sqrt
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import grid_setting
from EA_unified import run_ea_unified
from evaluate_unified import get_placedb
from order_generator import DynamicOrderGenerator, OrderGeneratorRegistry, create_context_from_placedb
from utils import _compute_macro_features


def gravity_entropy_order(ctx):
    """Compute the dynamic sequence incrementally on the macro netlist."""
    remaining = set(ctx.remaining_macros)
    order = []
    degree_area = {
        name: sqrt(ctx.node_info[name]["degree"] * ctx.node_info[name]["area"])
        for name in remaining
    }
    counts = dict.fromkeys(ctx.net_info, 0)
    sizes = {net: len(info["nodes"]) for net, info in ctx.net_info.items()}
    logs = {net: log1p(size) for net, size in sizes.items()}
    attraction = dict.fromkeys(remaining, 0.0)
    neighbors = {name: [] for name in remaining}
    for (left, right), shared_nets in ctx.connectivity.items():
        score = len(shared_nets) ** 1.5
        neighbors[left].append((right, score))
        neighbors[right].append((left, score))

    def priority(name):
        if not order:
            return -1000 * degree_area[name]
        partial, close_now, close_soon = 0.0, 0.0, 0.0
        for net in ctx.node_nets.get(name, ()):
            count, size = counts[net], sizes[net]
            ratio = count / size
            partial += 4 * ratio * (1 - ratio)
            unplaced_others = size - count - 1
            if unplaced_others == 0:
                close_now += 10 * logs[net]
            if unplaced_others <= 2:
                close_soon += 5 * logs[net]
        closure = close_now + close_soon
        return -(0.3 * attraction[name] + 0.2 * partial + 0.4 * closure + 0.1 * degree_area[name])

    # Break exact priority ties by macro name so the sequence is reproducible.
    while remaining:
        chosen = min(remaining, key=lambda name: (priority(name), name))
        remaining.remove(chosen)
        order.append(chosen)
        for net in ctx.node_nets.get(chosen, ()):
            counts[net] += 1
        for name, weight in neighbors[chosen]:
            attraction[name] += weight
    return order


class GravityEntropyOrder(DynamicOrderGenerator):
    name = "gravity_entropy"
    description = "OrderPlace adaptec1, equations 11-13"

    def __init__(self, order):
        self.order = order

    def generate_order(self, ctx):
        return [name for name in self.order if name in ctx.remaining_macros]

    def select_next(self, ctx):
        # Only the identities of placed macros affect these scores. Every
        # decode follows the same dynamic sequence, whatever its guide.
        return self.order[len(ctx.placed_macros)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=["gravity_entropy", "net_area_desc"], required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--init-rounds", type=int, default=100)
    parser.add_argument("--ea-rounds", type=int, default=3000)
    parser.add_argument("--save-dir", type=Path, required=True)
    args = parser.parse_args()
    if any(args.save_dir.glob("curve/*.csv")):
        parser.error("Choose a fresh output directory to avoid appending to an older trajectory.")
    args.save_dir.mkdir(parents=True, exist_ok=True)
    grid = grid_setting["adaptec1"]
    if args.strategy == "gravity_entropy":
        db = get_placedb("adaptec1")
        _compute_macro_features(db)
        start = perf_counter()
        context = create_context_from_placedb(db, grid["grid_num"], grid["grid_size"])
        order = gravity_entropy_order(context)
        assert len(order) == len(set(order)) == len(db.node_info)
        (args.save_dir / "order.json").write_text(json.dumps(order, indent=2) + "\n", encoding="utf-8")
        OrderGeneratorRegistry.register(GravityEntropyOrder(order))
        print(f"Compiled {len(order)} macro priorities in {perf_counter() - start:.2f}s", flush=True)

    start = perf_counter()
    hpwl = run_ea_unified(
        "adaptec1", args.seed, args.strategy, args.init_rounds, args.ea_rounds,
        save_dir=str(args.save_dir),
    )
    summary = {**vars(args), **grid, "final_macro_hpwl": hpwl, "elapsed_seconds": perf_counter() - start}
    (args.save_dir / "summary.json").write_text(json.dumps(summary, default=str, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

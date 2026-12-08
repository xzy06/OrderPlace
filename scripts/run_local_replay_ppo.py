"""Compare four macro selectors using the same fixed-macro WireMask replay."""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import random
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import learned_order_search as base
import placement_order_ea as engine
from run_single_decode_ppo import ELITE_LANES, Layout, atomic_pickle, digest, save_elite, select_elite
from transformer_order_search import request

KERNEL = Path("prior-kernels")
SOURCE = Path("result/single_decode_ppo_adaptec2_20261203")
OUTPUT = Path("result/local_replay_ppo_adaptec2_20261204")
LANES, HORIZON, RESTART_AFTER = 8, 8, 128
MODES = ("random_subset", "random_center", "heuristic_center", "ppo_center", "ppo_order")


def replay_kernel():
    """Keep the archived four-orientation search and its tie breaking."""
    from numba import njit
    compiled = {}
    for source, name in (("compiled_replay.py", "place"), ("compare_orientations.py", "decode")):
        module = ast.parse((KERNEL / source).read_text(encoding="utf-8-sig"))
        fn = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == name)
        fn.decorator_list = [ast.Name(id="njit", ctx=ast.Load())]
        compiled[name] = fn
    decode = compiled["decode"]
    decode.name = "decode_replay"
    decode.args.args.extend(ast.arg(arg=name) for name in ("fixed", "parent_angles"))
    old_angles = next(node for node in decode.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "angles" for target in node.targets))
    old_angles.value = ast.parse("parent_angles.copy()", mode="eval").body
    fixed = ast.parse("""for i in fixed:
    angle = angles[i]
    x, y = guide[i]
    place(i, x, y, occupied, placed, low, high, footprints[angle],
          starts, nets, offsets[angle], step)
""").body
    position = next(i for i, stmt in enumerate(decode.body) if isinstance(stmt, ast.For))
    decode.body[position:position] = fixed
    namespace = {"np": np, "njit": njit}
    exec(compile(ast.fix_missing_locations(ast.Module(body=list(compiled.values()), type_ignores=[])),
                 "fixed_macro_replay", "exec"), namespace)
    return namespace["decode_replay"]


def neighborhood(center, count, xy, connections, extent):
    distance = np.linalg.norm(xy - xy[center], axis=1)
    linkage = connections[center] / max(connections[center].max(), 1e-12)
    priority = .7 * linkage + .3 * np.exp(-distance / (.18 * extent))
    priority[center] = np.inf
    return np.argsort(-priority, kind="stable")[:count]


def replay_reward(parent, child, reference):
    if not np.isfinite(child):
        return -.2
    return max(-.1, 100 * (parent - child) / reference)


def replay(task):
    layout, chosen = task
    selected = np.zeros(len(layout.order), dtype=bool)
    selected[chosen] = True
    order = layout.order[selected[layout.order]]
    fixed = np.flatnonzero(~selected)
    xy, angles, score = REPLAY(order, layout.xy, *engine.kernel_args[:-1], fixed, layout.angles)
    return xy, angles, float(score)


def macro_features(layout, reference, stagnant):
    extent = engine.grid * engine.step
    pin = 2 * layout.xy[OWNERS] * engine.step + OFFSETS[layout.angles[OWNERS], PIN_IDS]
    low = np.full((NET_COUNT, 2), np.inf)
    high = np.full((NET_COUNT, 2), -np.inf)
    np.minimum.at(low, NETS, pin)
    np.maximum.at(high, NETS, pin)
    edge = (pin == low[NETS]) | (pin == high[NETS])
    pin_pressure = ((high[NETS] - low[NETS]) * edge).sum(axis=1) / DEGREE[NETS]
    pressure = np.bincount(OWNERS, weights=pin_pressure, minlength=len(layout.order))
    pressure = np.log1p(pressure / extent)
    sizes = engine.oriented[layout.angles, MACROS] / extent
    rank = np.empty(len(MACROS))
    rank[layout.order] = np.arange(len(MACROS)) / len(MACROS)
    return np.column_stack((layout.xy / engine.grid, sizes, pressure, STATIC[:, 2],
                            CONNECTIONS.sum(axis=1), rank, layout.angles / 3,
                            np.full(len(MACROS), layout.score / reference),
                            np.full(len(MACROS), min(stagnant / RESTART_AFTER, 1))))


def choose(mode, layout, count, rng, observation, action):
    if mode == "random_subset":
        return rng.choice(len(layout.order), size=count, replace=False)
    if mode == "random_center":
        center = rng.integers(len(layout.order))
    elif mode == "heuristic_center":
        pressure = observation[:, 4]
        likelihood = np.exp(3 * (pressure - pressure.max()))
        center = rng.choice(len(layout.order), p=likelihood / likelihood.sum())
    else:
        center = action
    return neighborhood(center, count, layout.xy, CONNECTIONS, engine.grid)


def starting_layouts(seed):
    archive = SOURCE / f"seed{seed}"
    source = archive / "elite_extension" / "order_and_swap" / "run_state.pkl"
    old = pickle.loads(source.read_bytes())
    original = pickle.loads((archive / "bank.pkl").read_bytes())
    choices = [old["best"], *(lane["layout"] for lane in old["lanes"]), *original]
    distinct = {}
    for layout in sorted(choices, key=lambda item: item.score):
        distinct.setdefault(digest(layout.xy, layout.angles), layout)
    bank = list(distinct.values())
    assert len(bank) >= LANES * 2
    return bank


def verify_kernel(layout):
    empty = np.empty(0, dtype=np.int64)
    xy, angles, score = replay((layout, empty))
    assert np.array_equal(xy, layout.xy) and np.array_equal(angles, layout.angles)
    assert score == layout.score
    actual = replay((layout, MACROS))
    expected = engine.decode(layout.order, layout.xy, *engine.kernel_args)
    assert actual[2] == expected[2]
    if np.isfinite(actual[2]):
        assert np.array_equal(actual[0], expected[0]) and np.array_equal(actual[1], expected[1])
    chosen = np.arange(0, len(MACROS), 5)
    xy, angles, score = replay((layout, chosen))
    if np.isfinite(score):
        fixed = np.setdiff1d(MACROS, chosen)
        assert np.array_equal(xy[fixed], layout.xy[fixed]) and np.array_equal(angles[fixed], layout.angles[fixed])
        engine.check_layout(engine.adapter, xy, angles, engine.oriented, score)


def update_replay_order(order, slots, features, action):
    priority = np.linspace(1., 0., len(slots)) + .30 * (features @ np.tanh(action))
    result = order.copy()
    result[slots] = order[slots[np.argsort(-priority, kind="stable")]]
    return result


def order_context_for(parent, chosen, center, reference, stagnant):
    slots = np.flatnonzero(np.isin(parent.order, chosen))
    ids = parent.order[slots]
    macros = macro_features(parent, reference, stagnant)
    connection_to_replay = CONNECTIONS[np.ix_(ids, ids)].sum(axis=1)
    connection_to_fixed = macros[ids, 6] - connection_to_replay
    area = np.log(macros[ids, 2] * macros[ids, 3])
    aspect = np.abs(np.log(macros[ids, 2] / macros[ids, 3]))
    center_distance = np.linalg.norm(macros[ids, :2] - macros[center, :2], axis=1)
    edge_distance = np.minimum(macros[ids, :2], 1 - macros[ids, :2]).min(axis=1)
    values = np.column_stack((area, aspect, macros[ids, 4], macros[ids, 5], connection_to_replay,
                              connection_to_fixed, center_distance, edge_distance))
    avg, spread = values.mean(axis=0), values.std(axis=0)
    features = ((values - avg) / np.maximum(spread, 1e-6)).clip(-2., 2.)
    selected_rank = slots / len(parent.order)
    summary = [*avg.tolist(), *spread.tolist(), float(selected_rank.mean()), float(selected_rank.std()),
               parent.score / reference, min(stagnant / RESTART_AFTER, 1)]
    return {"scalars": summary}, (chosen, slots, features)


def order_context(lanes, seed, count, reference):
    states, replay_sets = [], []
    for i, lane in enumerate(lanes):
        parent = lane["layout"]
        rng = np.random.default_rng([seed, i, lane["attempt"]])
        chosen = choose("random_center", parent, count, rng, None, None)
        observation, details = order_context_for(parent, chosen, chosen[0], reference, lane["stagnant"])
        states.append(observation)
        replay_sets.append(details)
    return states, replay_sets


def states_for(lanes, reference):
    return [
        {"scalars": macro_features(lane["layout"], reference, lane["stagnant"]).tolist()}
        for lane in lanes
    ]


def run(args, pool, state, bank, policy, directory, count):
    lanes, stats = state["lanes"], state["stats"]
    reference = getattr(args, "reference", bank[0].score)
    train_policy = policy is not None and getattr(args, "train_policy", True)
    start = perf_counter()
    milestones = sorted({limit for limit in (512, 2048, 4096, args.budget) if limit <= args.budget})
    dynamic_order = args.mode == "ppo_order"
    elite_search = getattr(args, "elite_search", False)
    if elite_search:
        milestones = args.milestones

    def observations_for_policy():
        if dynamic_order:
            return order_context(lanes, args.seed, count, reference)
        return states_for(lanes, reference), None
    for limit in milestones:
        path = directory / f"budget_{limit}.json"
        if limit <= getattr(args, "start_at", 0):
            continue
        if path.exists():
            stored = base.read_rows(path)
            if stored.get("stop_reason") is not None:
                return stored
            continue
        assert stats["evaluations"] <= limit
        metrics = state.get("metrics")
        while stats["evaluations"] < limit:
            rollout = []
            for _ in range(HORIZON):
                observations, replay_sets = observations_for_policy() if policy is not None else (None, None)
                sample = request(policy, "sample", states=observations,
                                 sample_index=stats["evaluations"] // LANES) if policy is not None else None
                tasks = []
                for i, lane in enumerate(lanes):
                    parent = lane["layout"]
                    if dynamic_order:
                        chosen, slots, features = replay_sets[i]
                        order = update_replay_order(parent.order, slots, features, sample["actions"][i])
                        stats["changed_order"] += int(not np.array_equal(order, parent.order))
                        task_layout = Layout(order, parent.weights, parent.xy, parent.angles, parent.score)
                    else:
                        rng = np.random.default_rng([args.seed, i, lane["attempt"]])
                        features = macro_features(parent, reference, lane["stagnant"]) if args.mode == "heuristic_center" else None
                        center = sample["actions"][i] if sample is not None else None
                        chosen = choose(args.mode, parent, count, rng, features, center)
                        task_layout = parent
                    tasks.append((task_layout, chosen))
                    lane["attempt"] += 1
                    lane["stagnant"] += 1
                rewards = []
                for lane, (proposed, _), (xy, angles, score) in zip(lanes, tasks, pool.map(replay, tasks), strict=True):
                    parent = lane["layout"]
                    stats["evaluations"] += 1
                    rewards.append(replay_reward(parent.score, score, reference))
                    if np.isfinite(score):
                        stats["legal"] += 1
                        if score < parent.score:
                            child = Layout(proposed.order, proposed.weights, xy, angles, score)
                            lane.update(layout=child, stagnant=0)
                            stats["accepted"] += 1
                            if elite_search:
                                save_elite(state["elite_archive"], child)
                                stats["elite_accepted"] += int(lane.get("elite_source", False))
                            if score < state["best"].score:
                                state["best"] = child
                                stats["global_improvements"] += 1
                                if elite_search:
                                    stats["elite_global_improvements"] += int(lane.get("elite_source", False))
                    state["history"].append(state["best"].score)
                continuation = [1] * LANES
                for i, lane in enumerate(lanes):
                    if lane["stagnant"] >= RESTART_AFTER:
                        layout = None
                        if elite_search and i < ELITE_LANES:
                            layout = select_elite(state["elite_archive"], lanes, i, lane["restarts"])
                        lane["restarts"] += 1
                        if elite_search:
                            lane["elite_source"] = layout is not None
                            stats["elite_restarts"] += int(layout is not None)
                        if layout is None:
                            layout = bank[(i + LANES * lane["restarts"]) % len(bank)]
                        lane.update(layout=layout, stagnant=0)
                        continuation[i] = 0
                        stats["restarts"] += 1
                if train_policy:
                    rollout.append(dict(states=observations, rewards=rewards, active=[1] * LANES,
                                        continuation=continuation, **sample))
                if stats["evaluations"] == limit:
                    break
            state["updates"] += 1
            train_stats = {}
            if train_policy:
                if stats["evaluations"] == args.budget:
                    rollout[-1]["continuation"] = [0] * LANES
                    bootstrap = [0.] * LANES
                else:
                    bootstrap = request(policy, "value", states=observations_for_policy()[0])["values"]
                train_stats = request(policy, "update", rollout=rollout, bootstrap=bootstrap,
                                      checkpoint=str(directory / f"policy_{state['updates']:04d}.pt"))
            elapsed = state["previous_seconds"] + perf_counter() - start
            state["seconds"] = elapsed
            metrics = dict(stats, best=state["best"].score, seconds=round(elapsed, 2), **train_stats)
            state["metrics"] = metrics
            atomic_pickle(directory / "state.pkl", state)
            base.write_json(directory / "progress.json", metrics)
            print("UPDATE", json.dumps(metrics), flush=True)
        if limit == 4096 and args.budget > limit:
            atomic_pickle(directory / "best_4096.pkl", state["best"])
        if elite_search:
            checked = (limit - args.first_check) % args.window == 0
            gain = ((state["history"][limit - args.window] - state["best"].score)
                    / state["history"][limit - args.window]) if checked else None
            stop = "converged" if gain is not None and gain < args.minimum_gain else None
            if stop is None and limit == args.budget:
                stop = "decode_cap"
            metrics = dict(metrics, stop_reason=stop, window_gain=gain)
        base.write_json(path, metrics)
        print("MILESTONE", limit, json.dumps(metrics), flush=True)
        if elite_search and metrics["stop_reason"] is not None:
            return metrics
    return None


def prepare_runtime(dataset="adaptec2", orientations=4):
    global REPLAY, NETS, OWNERS, OFFSETS, NET_COUNT, MACROS, PIN_IDS, DEGREE, STATIC, CONNECTIONS
    _, (STATIC, CONNECTIONS) = base.prepare(dataset, KERNEL, orientations, False)
    _, starts, NETS, OFFSETS, NET_COUNT, *_ = engine.kernel_args
    MACROS = np.arange(len(engine.names))
    PIN_IDS = np.arange(len(NETS))
    OWNERS = np.repeat(MACROS, np.diff(starts))
    DEGREE = np.bincount(NETS, minlength=NET_COUNT)
    REPLAY = replay_kernel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(2026, 2027, 2028), required=True)
    parser.add_argument("--percent", type=int, choices=(10, 30), required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--width", type=int, choices=(48, 192), default=48)
    parser.add_argument("--torch-python", default="/data0/cjy_cxsj/miniconda3/envs/cvpr/bin/python")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.budget <= 0 or args.budget % LANES:
        parser.error("budget must be a positive multiple of the lane count")
    prepare_runtime()
    bank = starting_layouts(args.seed)
    verify_kernel(bank[0])
    print("KERNEL_VERIFIED", args.seed, len(bank), bank[0].score, flush=True)
    if args.check:
        return
    count = max(1, len(MACROS) * args.percent // 100)
    directory = args.output_root / f"seed{args.seed}" / f"replay{args.percent}" / args.mode
    if args.mode == "ppo_order":
        directory = directory / f"width{args.width}"
    directory.mkdir(parents=True, exist_ok=True)
    config = dict(seed=args.seed, percent=args.percent, mode=args.mode, budget=args.budget,
                  selected_macros=count, total_macros=len(MACROS), initial_scores=[x.score for x in bank[:LANES]])
    if args.mode == "ppo_order":
        config["width"] = args.width
    config_path = directory / "config.json"
    if config_path.exists() and base.read_rows(config_path) != config:
        raise RuntimeError("Existing experiment configuration differs")
    base.write_json(config_path, config)
    if (directory / "result.json").exists():
        return
    checkpoint = directory / "state.pkl"
    if checkpoint.exists():
        state = pickle.loads(checkpoint.read_bytes())
    else:
        state = dict(lanes=[dict(layout=x, attempt=0, stagnant=0, restarts=0) for x in bank[:LANES]],
                     stats=dict(evaluations=0, legal=0, accepted=0, global_improvements=0, restarts=0),
                     best=bank[0], history=[bank[0].score], updates=0, seconds=0.)
    if args.mode == "ppo_order":
        state["stats"].setdefault("changed_order", 0)
    state["previous_seconds"] = state["seconds"]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        pool.submit(len, ()).result()
        context = nullcontext(None)
        if args.mode in ("ppo_center", "ppo_order"):
            if args.mode == "ppo_order":
                inputs = len(order_context(state["lanes"], args.seed, count, bank[0].score)[0][0]["scalars"])
                policy_script = "weight_cnn_ppo_policy.py"
                flags = ["--scalar-count", str(inputs), "--weight-count", "8", "--device", "cpu",
                         "--hidden", str(args.width)]
            else:
                policy_script = "local_replay_ppo_policy.py"
                flags = ["--inputs", str(macro_features(bank[0], bank[0].score, 0).shape[1])]
            launch = [args.torch_python, "-u", str(Path(__file__).with_name(policy_script)), "--seed", str(args.seed),
                      *flags, "--checkpoint", str(directory / f"policy_{state['updates']:04d}.pt")]
            if state["updates"] and not Path(launch[-1]).exists():
                raise RuntimeError("Missing PPO checkpoint")
            context = subprocess.Popen(launch, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        with context as policy:
            if policy is not None:
                print("POLICY", json.loads(policy.stdout.readline()), flush=True)
            try:
                run(args, pool, state, bank, policy, directory, count)
            finally:
                if policy is not None:
                    policy.stdin.close()
    if args.budget > 4096:
        best_at_4096 = pickle.loads((directory / "best_4096.pkl").read_bytes())
        score_snapshot(best_at_4096, args.seed, directory, state["history"][:4097], "checkpoint4096")
    report = score_snapshot(state["best"], args.seed, directory, state["history"], "best")
    base.write_json(directory / "result.json", dict(report, **state["stats"], seconds=state["seconds"],
                                                   initial_mhpwl=bank[0].score))
    print("FINAL", report, state["stats"], flush=True)


def score_snapshot(best, seed, directory, history, label, *, converged=False,
                   dataset="adaptec2", orientations=4):
    trial = engine.Trial(label, best.order, seed, random.Random(), score=best.score,
                         xy=best.xy, angles=best.angles, history=history, plateau=converged)
    with TemporaryDirectory(dir=directory) as staging:
        report = engine.report_trial(trial, Path(staging), KERNEL / "kim_lp_reference.py",
                                     dataset, orientations, True)
        target = directory / f"{label}_{seed}"
        if not target.exists():
            (Path(staging) / target.name).rename(target)
        lp = base.read_rows(target / "kim_lp_summary.json")
        assert lp["solver"] == "highs-ipm" and lp["after"] == report["after_lp"]
    return report


if __name__ == "__main__":
    main()


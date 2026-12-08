"""Train outer-free PPO with one WireMask decode per layout proposal."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import blake2b
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import random
from shutil import copy2
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import learned_order_search as base
import placement_order_ea as engine
from transformer_order_search import request
from weight_cnn_ppo_search import GRID, layout_image

ROOT = Path("result/single_decode_ppo_adaptec2_20261203")
ARCHIVE = Path("result/weight_cnn_ppo_8_adaptec2_20261202")
KERNEL = Path("prior-kernels")
LANES, HORIZON, RESTART_AFTER, BANK_SIZE = 8, 8, 128, 24
MILESTONES = (512, 2048, 8192)
EXTENSION_WINDOW = 5000
EXTENSION_FIRST_CHECK = MILESTONES[-1] + 2 * EXTENSION_WINDOW
EXTENSION_MIN_GAIN = 0.005
ELITE_LANES, ELITE_CAPACITY = 4, 16


@dataclass
class Layout:
    order: np.ndarray
    weights: np.ndarray
    xy: np.ndarray
    angles: np.ndarray
    score: float


def swap_guides(xy, pair):
    if pair is None:
        return xy
    guide = xy.copy()
    a, b = pair
    guide[[a, b]] = xy[[b, a]]
    return guide


def exchange_maps(xy, pair, extent):
    maps = np.zeros((2, GRID, GRID), dtype=np.float32)
    if pair is not None:
        (ax, ay), (bx, by) = (xy[list(pair)] * GRID // extent).clip(0, GRID - 1)
        maps[0, ay, ax] += 1
        maps[0, by, bx] -= 1
        maps[1] = -maps[0]
    return maps


def improvement(parent, child, initial):
    return 0.0 if child is None else 100 * max(0.0, parent - child) / initial


def next_start(lane, restarts, size):
    return (lane + LANES * restarts) % size


def decode(task):
    order, guide = task
    return engine.decode(order, guide, *engine.kernel_args)


def decode_interval(task):
    order, parent_xy, pairs = task
    guide_xy = parent_xy
    best = np.inf
    results = []
    for pair in pairs:
        xy, angles, score = decode((order, swap_guides(guide_xy, pair)))
        results.append((xy, angles, score))
        if score < best:
            guide_xy, best = xy, score
    return results


def init_candidate(task):
    row, seed = task
    order = np.asarray(row["order"], dtype=np.int64)
    trial = engine.initialize("warm", order, seed, 100)
    if np.isfinite(trial.score):
        return Layout(order, np.asarray(row["weights"]), trial.xy, trial.angles, trial.score)
    return None


def atomic_pickle(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(pickle.dumps(data))
    temporary.replace(path)


def digest(*arrays):
    key = blake2b(digest_size=16)
    for array in arrays:
        key.update(array.tobytes())
    return key.digest()


def save_elite(archive, layout):
    key = digest(layout.xy, layout.angles)
    archive.setdefault(key, layout)
    if len(archive) > ELITE_CAPACITY:
        archive.pop(max(archive, key=lambda k: archive[k].score))


def select_elite(archive, lanes, lane, previous_restarts):
    occupied = {digest(item["layout"].xy, item["layout"].angles) for item in lanes}
    available = sorted((layout for key, layout in archive.items() if key not in occupied),
                       key=lambda layout: layout.score)
    if available:
        return available[(lane + previous_restarts) % min(ELITE_LANES, len(available))]
    return None


def prepare_bank(root, seed, workers, features):
    path = root / "bank.pkl"
    if path.exists():
        return
    archive = ARCHIVE / f"seed{seed - 1113}"
    config = json.loads((archive / "config.json").read_text())
    assert config["inner_seed"] == seed
    rows = base.read_rows(archive / "shared/scores.json")
    ranked = sorted((row for row in rows if row["score"] is not None), key=lambda row: row["score"])
    assert all(np.array_equal(base.weighted_order(row["weights"], *features), row["order"]) for row in ranked)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        bank = [candidate for candidate in pool.map(init_candidate, [(row, seed) for row in ranked[:BANK_SIZE]])
                if candidate is not None]
    if len(bank) < LANES * 2:
        raise RuntimeError(f"Too few legal initial layouts: {len(bank)}")
    for layout in bank:
        engine.check_layout(engine.adapter, layout.xy, layout.angles, engine.oriented, layout.score)
    atomic_pickle(path, bank)
    print("BANK_READY", len(bank), "100 initializations each", [row.score for row in bank[:LANES]], flush=True)


def observe(layout, pair, reference, path):
    raster = layout_image(layout.xy * engine.step, layout.angles, layout.order, layout.score)
    # Keep exchange locations exact in the scalars even if two points fall in one raster cell.
    geometry = np.zeros((2, 4))
    if pair is not None:
        ids = list(pair)
        geometry[:, :2] = layout.xy[ids] / engine.grid
        geometry[:, 2:] = engine.oriented[layout.angles[ids], ids] / (engine.grid * engine.step)
    image = np.concatenate((raster, exchange_maps(layout.xy, pair, engine.grid)))
    np.savez(path, image=image)
    return dict(scalars=[*layout.weights.tolist(), layout.score / reference, *geometry.ravel().tolist()],
                image=str(path))


def exchange_pair(seed, lane, attempt, count, swap):
    if not swap:
        return None
    # Position in a fixed random sequence depends only on seed, lane, and proposal index.
    stream = random.Random(f"{seed}:{lane}:{attempt}:exchanges")
    return tuple(sorted(stream.sample(range(count), 2)))


def initial_state(bank):
    lanes = [dict(layout=layout, initial=layout.score, restarts=0, stagnant=0, proposals=0, seen=set())
             for layout in bank[:LANES]]
    best = min(bank[:LANES], key=lambda layout: layout.score)
    return dict(lanes=lanes, best=best, history=[best.score], orders=set(), layouts=set(),
                totals=dict(proposals=0, duplicates=0, decodes=0, illegal=0, accepted=0, restarts=0, restart_bests=0), updates=0)


def accept_candidate(state, lane, child):
    totals = state["totals"]
    score = child.score
    lane.update(layout=child, stagnant=0)
    totals["accepted"] += 1
    if "elite_archive" in state:
        save_elite(state["elite_archive"], child)
        if lane.get("restart_source") == "elite":
            totals["elite_accepted"] += 1
            if not lane["elite_episode_improved"]:
                totals["elite_improved_episodes"] += 1
                lane["elite_episode_improved"] = True
    if score < state["best"].score:
        state["best"] = child
        if "elite_archive" in state and lane.get("restart_source") == "elite":
            totals["elite_global_improvements"] += 1


def generate_step(state, seed, mode, pool, features, policy, directory, step, limit, interval):
    totals = state["totals"]
    lanes = state["lanes"]
    swapping = mode != "order_only"
    pairs = [exchange_pair(seed, i, lane["proposals"], len(lane["layout"].order), swapping)
             for i, lane in enumerate(lanes)]
    sample = None
    if policy is not None:
        states = [observe(lane["layout"], pair, lane["initial"], directory / f"{step}_{i}.npz")
                  for i, (lane, pair) in enumerate(zip(lanes, pairs, strict=True))]
        sample = request(policy, "sample", states=states)

    if interval > 1:
        return generate_interval_step(state, seed, pool, features, states, sample, limit, interval)

    active = [0] * LANES
    rewards = [0.0] * LANES
    tasks, candidates = [], []
    for i, (lane, pair) in enumerate(zip(lanes, pairs, strict=True)):
        if totals["decodes"] + len(tasks) >= limit:
            break
        parent = lane["layout"]
        weights, order = parent.weights, parent.order
        if sample is not None:
            weights = np.clip(weights + 0.35 * np.tanh(sample["actions"][i]), -1, 1)
            order = base.weighted_order(weights, *features)
        guide = swap_guides(parent.xy, pair)
        active[i] = 1
        totals["proposals"] += 1
        lane["proposals"] += 1
        lane["stagnant"] += 1
        state["orders"].add(digest(order))
        key = digest(order, guide)
        if key in lane["seen"]:
            # Strict improvement makes a previously seen result unable to improve this lane.
            totals["duplicates"] += 1
            continue
        lane["seen"].add(key)
        tasks.append((order, guide))
        candidates.append((i, order, weights))

    for (i, order, weights), (xy, angles, score) in zip(candidates, pool.map(decode, tasks), strict=True):
        lane = lanes[i]
        totals["decodes"] += 1
        legal = np.isfinite(score)
        if legal:
            state["layouts"].add(digest(xy, angles))
            parent = lane["layout"]
            rewards[i] = improvement(parent.score, score, lane["initial"])
            if score < parent.score:
                child = Layout(order, weights, xy, angles, float(score))
                accept_candidate(state, lane, child)
        else:
            totals["illegal"] += 1
        state["history"].append(state["best"].score)
    if sample is not None:
        return dict(states=states, active=active, rewards=rewards, continuation=[1] * LANES, **sample)
    return None


def generate_interval_step(state, seed, pool, features, states, sample, limit, interval):
    totals = state["totals"]
    active, rewards = [0] * LANES, [0.0] * LANES
    tasks, candidates = [], []
    remaining = limit - totals["decodes"]
    for i, lane in enumerate(state["lanes"]):
        if remaining == 0:
            break
        parent = lane["layout"]
        size = min(remaining, interval)
        remaining -= size
        weights = np.clip(parent.weights + 0.35 * np.tanh(sample["actions"][i]), -1, 1)
        order = base.weighted_order(weights, *features)
        pairs = tuple(exchange_pair(seed, i, lane["proposals"] + k, len(order), True) for k in range(size))
        tasks.append((order, parent.xy, pairs))
        candidates.append((i, order, weights))
        active[i] = 1
        lane["proposals"] += size
        lane["stagnant"] += size
        state["orders"].add(digest(order))
        totals["proposals"] += size
        totals["intervals"] += 1
    for (i, order, weights), results in zip(candidates, pool.map(decode_interval, tasks), strict=True):
        lane = state["lanes"][i]
        parent = lane["layout"]
        best = min(results, key=lambda result: result[2])
        totals["decodes"] += len(results)
        for xy, angles, score in results:
            if np.isfinite(score):
                state["layouts"].add(digest(xy, angles))
            else:
                totals["illegal"] += 1
        state["history"].extend([state["best"].score] * (len(results) - 1))
        first_score = results[0][2]
        if first_score >= parent.score:
            totals["interval_first_no_gain"] += 1
        if not np.isfinite(first_score):
            totals["interval_first_illegal"] += 1
        xy, angles, score = best
        if score < parent.score:
            rewards[i] = improvement(parent.score, score, lane["initial"])
            if first_score >= parent.score:
                totals["interval_delayed_accepts"] += 1
                totals["interval_delayed_gain"] += float(parent.score - score)
                if score < state["best"].score:
                    totals["interval_delayed_global"] += 1
                if not np.isfinite(first_score):
                    totals["interval_illegal_recovered"] += 1
            accept_candidate(state, lane, Layout(order, weights, xy, angles, float(score)))
        state["history"].append(state["best"].score)
    return dict(states=states, active=active, rewards=rewards, continuation=[1] * LANES, **sample)


def extension_budgets(maximum):
    checks = range(EXTENSION_FIRST_CHECK, maximum + 1, EXTENSION_WINDOW)
    return sorted({*checks, maximum})


def window_gain(history, count):
    if count < EXTENSION_FIRST_CHECK or (count - EXTENSION_FIRST_CHECK) % EXTENSION_WINDOW:
        return None
    previous = history[count - EXTENSION_WINDOW]
    return (previous - history[count]) / previous


def restart_lanes(state, bank, stopped):
    totals = state["totals"]
    for i, (lane, reset) in enumerate(zip(state["lanes"], stopped, strict=True)):
        if reset:
            lane["restarts"] += 1
            new = None
            if "elite_archive" in state and i < ELITE_LANES:
                new = select_elite(state["elite_archive"], state["lanes"], i, lane["restarts"] - 1)
            if new is None:
                new = bank[next_start(i, lane["restarts"], len(bank))]
                if "elite_archive" in state:
                    lane["restart_source"] = "bank"
            else:
                totals["elite_restarts"] += 1
                lane.update(restart_source="elite", elite_episode_improved=False)
            lane.update(layout=new, initial=new.score, stagnant=0, seen=set())
            totals["restarts"] += 1
            if new.score < state["best"].score:
                state["best"] = new
                state["history"][-1] = new.score
                totals["restart_bests"] += 1


def run_batches(state, seed, mode, pool, features, policy, bank, output, maximum, extend, interval):
    since = perf_counter()
    milestones = (extension_budgets(maximum) if extend else
                  sorted({n for n in MILESTONES if n <= maximum} | {maximum}))
    totals = state["totals"]
    path = output / "run_state.pkl"
    for limit in milestones:
        milestone = output / f"budget_{limit}.json"
        if milestone.exists():
            stop_reason = base.read_rows(milestone).get("stop_reason")
            if stop_reason is not None:
                return stop_reason
            continue
        while totals["decodes"] < limit and totals["proposals"] < 8 * limit:
            with TemporaryDirectory(prefix="ppo_", dir="/dev/shm") as tmp:
                directory = Path(tmp)
                rollout = []
                for step in range(HORIZON):
                    record = generate_step(state, seed, mode, pool, features, policy, directory, step,
                                           limit, interval)
                    if record is not None:
                        rollout.append(record)
                    at_limit = totals["decodes"] >= limit or totals["proposals"] >= 8 * limit
                    if interval > 1 and ((step + 1) * interval % HORIZON == 0 or at_limit):
                        stopped = [lane["stagnant"] >= RESTART_AFTER for lane in state["lanes"]]
                        record["continuation"] = [int(not reset) for reset in stopped]
                        restart_lanes(state, bank, stopped)
                    if at_limit:
                        break
                stopped = [lane["stagnant"] >= RESTART_AFTER for lane in state["lanes"]]
                if policy is not None:
                    terminal = totals["decodes"] >= maximum or totals["proposals"] >= 8 * maximum
                    if interval == 1:
                        rollout[-1]["continuation"] = [int(not (reset or terminal)) for reset in stopped]
                    elif terminal:
                        rollout[-1]["continuation"] = [0] * LANES
                    bootstrap = [0.0] * LANES
                    if any(rollout[-1]["continuation"]):
                        more = [observe(lane["layout"], exchange_pair(seed, i, lane["proposals"],
                                        len(lane["layout"].order), mode != "order_only"),
                                        lane["initial"], directory / f"next_{i}.npz")
                                for i, lane in enumerate(state["lanes"])]
                        bootstrap = request(policy, "value", states=more)["values"]
                    policy_ckpt = output / f"policy_{state['updates'] + 1:04d}.pt"
                    request(policy, "update", rollout=rollout, bootstrap=bootstrap, checkpoint=str(policy_ckpt))
            if interval == 1:
                restart_lanes(state, bank, stopped)
            state["updates"] += 1
            atomic_pickle(path, state)
            metrics = dict(totals, unique_orders=len(state["orders"]), unique_layouts=len(state["layouts"]),
                           best=state["best"].score, seconds=round(perf_counter() - since, 1))
            base.write_json(output / "progress.json", metrics)
            print("UPDATE", state["updates"], metrics, flush=True)
        gain = window_gain(state["history"], limit) if extend and totals["decodes"] == limit else None
        stop_reason = None
        if gain is not None and gain < EXTENSION_MIN_GAIN:
            stop_reason = "converged"
        elif limit == maximum:
            stop_reason = "decode_cap" if totals["decodes"] == limit else "proposal_cap"
        base.write_json(milestone, dict(
            totals, unique_orders=len(state["orders"]), unique_layouts=len(state["layouts"]),
            best=state["best"].score, reached_budget=totals["decodes"] == limit,
            previous_window_gain=gain, stop_reason=stop_reason))
        print("MILESTONE", limit, totals, "best", state["best"].score, "gain", gain, stop_reason, flush=True)
        if stop_reason is not None:
            return stop_reason


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(2026, 2027, 2028), required=True)
    parser.add_argument("--mode", choices=("prepare", "order_only", "order_and_swap", "swap_only"), required=True)
    parser.add_argument("--torch-python", type=Path)
    parser.add_argument("--max-decodes", type=int)
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--elite-restarts", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--interval", type=int, choices=(1, 4), default=1)
    args = parser.parse_args()
    if args.max_decodes is None:
        args.max_decodes = 65536 if args.extend else MILESTONES[-1]
    if args.extend and (args.mode == "prepare" or args.max_decodes < EXTENSION_FIRST_CHECK):
        parser.error("--extend requires a search mode and at least 18,192 total decodes")
    if args.elite_restarts and not (args.extend and args.mode == "order_and_swap"):
        parser.error("--elite-restarts requires --extend --mode order_and_swap")
    if args.interval > 1 and not args.elite_restarts:
        parser.error("--interval 4 requires the paired elite-restart extension")
    root = ROOT / f"seed{args.seed}"
    root.mkdir(parents=True, exist_ok=True)
    _, features = base.prepare("adaptec2", KERNEL, 4, False)
    assert (engine.grid, engine.step) == (158, 96)
    if args.mode == "prepare":
        prepare_bank(root, args.seed, args.workers, features)
        return
    bank = pickle.loads((root / "bank.pkl").read_bytes())
    source = root / args.mode
    output = root / "extended" / args.mode if args.extend else source
    if args.elite_restarts:
        output = root / "elite_extension" / args.mode
    if args.interval > 1:
        output = root / f"interval{args.interval}_extension" / args.mode
    output.mkdir(parents=True, exist_ok=True)
    config = dict(seed=args.seed, mode=args.mode, max_decodes=args.max_decodes, lanes=LANES,
                  horizon=HORIZON, restart_after=RESTART_AFTER, bank_size=len(bank))
    if args.extend:
        config.update(resumed_from=MILESTONES[-1], first_check=EXTENSION_FIRST_CHECK,
                      convergence_window=EXTENSION_WINDOW, minimum_gain=EXTENSION_MIN_GAIN)
    if args.elite_restarts:
        config.update(elite_lanes=ELITE_LANES, elite_capacity=ELITE_CAPACITY)
    if args.interval > 1:
        config["interval"] = args.interval
    if (output / "config.json").exists() and base.read_rows(output / "config.json") != config:
        raise RuntimeError("Existing run configuration differs")
    base.write_json(output / "config.json", config)
    if (output / "result.json").exists():
        return
    checkpoint = output / "run_state.pkl"
    use_policy = args.mode != "swap_only"
    if args.extend and not checkpoint.exists():
        assert base.read_rows(source / "result.json")["decodes"] == MILESTONES[-1]
        archived_state = pickle.loads((source / checkpoint.name).read_bytes())
        assert archived_state["totals"]["decodes"] == MILESTONES[-1]
        assert len(archived_state["history"]) == MILESTONES[-1] + 1
        if use_policy:
            policy_name = f"policy_{archived_state['updates']:04d}.pt"
            copy2(source / policy_name, output / policy_name)
        if args.elite_restarts:
            archive = {}
            for layout in [archived_state["best"], *(lane["layout"] for lane in archived_state["lanes"])]:
                save_elite(archive, layout)
            archived_state["elite_archive"] = archive
            archived_state["totals"].update(elite_restarts=0, elite_accepted=0, elite_improved_episodes=0,
                                            elite_global_improvements=0)
        if args.interval > 1:
            archived_state["totals"].update(intervals=0, interval_first_no_gain=0, interval_first_illegal=0,
                                            interval_delayed_accepts=0, interval_delayed_gain=0.0,
                                            interval_delayed_global=0, interval_illegal_recovered=0)
        atomic_pickle(checkpoint, archived_state)
        print("RESUMED", archived_state["totals"], "updates", archived_state["updates"], flush=True)
    state = pickle.loads(checkpoint.read_bytes()) if checkpoint.exists() else initial_state(bank)
    if use_policy and state["updates"] and not (output / f"policy_{state['updates']:04d}.pt").is_file():
        raise RuntimeError("Missing continuation policy checkpoint")
    command = []
    if use_policy:
        assert args.torch_python is not None
        command = [str(args.torch_python), "-u", str(Path(__file__).with_name("weight_cnn_ppo_policy.py")),
                   "--image", "--weight-count", "8", "--image-channels", "5", "--scalar-count", "17",
                   "--device", "cpu", "--seed", str(args.seed),
                   "--checkpoint", str(output / f"policy_{state['updates']:04d}.pt")]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        pool.submit(len, ()).result()
        context = (subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
                   if use_policy else nullcontext(None))
        with context as policy:
            if policy is not None:
                print("POLICY", json.loads(policy.stdout.readline()), flush=True)
            try:
                stop_reason = run_batches(state, args.seed, args.mode, pool, features, policy, bank,
                                          output, args.max_decodes, args.extend, args.interval)
            finally:
                if policy is not None:
                    policy.stdin.close()

    best = state["best"]
    trial = engine.Trial("best", best.order, args.seed, random.Random(), score=best.score,
                         xy=best.xy, angles=best.angles, history=state["history"],
                         plateau=stop_reason == "converged")
    with TemporaryDirectory(dir=output) as staging:
        report = engine.report_trial(trial, Path(staging), KERNEL / "kim_lp_reference.py", "adaptec2", 4, True)
        layout_path = output / f"best_{args.seed}"
        if not layout_path.exists():
            (Path(staging) / layout_path.name).rename(layout_path)
        lp = json.loads((layout_path / "kim_lp_summary.json").read_text())
        assert lp["after"] == report["after_lp"] and lp["solver"] == "highs-ipm"
    base.write_json(output / "result.json", dict(report, **state["totals"], weights=best.weights.tolist(),
                                                stop_reason=stop_reason,
                                                reached_budget=state["totals"]["decodes"] == args.max_decodes))
    print("FINAL", report, state["totals"], flush=True)


if __name__ == "__main__":
    main()


"""Compare sequential contextual BO against frozen scores and random replay choices."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import ndtr

import learned_order_search as base
import run_local_replay_ppo as local
from run_replay_bc_then_ppo import EXPERT, SEEDS, make_bank
from run_single_decode_ppo import Layout, atomic_pickle
from run_supervised_replay_order import shape_candidates

ROOT = Path("result/contextual_bo_replay_adaptec2_20261204")
MODES = ("random", "frozen_prior", "contextual_bo", "full_eval")
CANDIDATES, PROBES, LANES = 48, 8, 8
FULL_EQUAL_COST = 8064
FULL_EQUAL_SCENES = 49152


class ContextPrior:
    def __init__(self, path):
        with np.load(path) as data:
            train = data["split"] == 0
            state = data["state"][train].astype(float)
            self.mean = state.mean(axis=0)
            self.scale = state.std(axis=0).clip(.01)
            self.state = self.normalize(state)
            self.actions = np.tanh(data["actions"][train])
            self.utility = data["utility"][train].astype(float)
            self.valid = data["valid"][train]

    def normalize(self, state):
        return ((state - self.mean) / self.scale).clip(-8, 8)

    def predict(self, state, candidates):
        distance = np.square(self.state - self.normalize(state)).mean(axis=1)
        nearest = np.argpartition(distance, 11)[:12]
        context = np.exp(-.5 * (distance[nearest] - distance[nearest].min()))
        actions = self.actions[nearest].reshape(-1, 8)
        weight_distance = cdist(np.tanh(candidates), actions, metric="sqeuclidean")
        reliability = np.exp(-weight_distance / .5)
        reliability *= np.repeat(context, self.actions.shape[1])
        reliability *= self.valid[nearest].ravel()
        return (reliability @ self.utility[nearest].ravel()) / reliability.sum(axis=1).clip(1e-12)


def next_ei(prior, kernel, observed_ids, observations, noise=.04):
    seen = np.asarray(observed_ids)
    picked = kernel[np.ix_(seen, seen)].copy()
    picked.flat[::len(seen) + 1] += noise
    chol = cho_factor(picked)
    cross = kernel[seen, :]
    residual = np.asarray(observations) - prior[seen]
    mean = prior + cross.T @ cho_solve(chol, residual)
    variance = (np.diag(kernel) - (cross * cho_solve(chol, cross)).sum(axis=0)).clip(1e-10)
    sigma = np.sqrt(variance)
    advantage = mean - max(observations) - .01
    z = advantage / sigma
    ei = advantage * ndtr(z) + sigma * np.exp(-.5 * z**2) / np.sqrt(2 * np.pi)
    ei[seen] = -np.inf
    return int(np.argmax(ei))


def candidate_kernel(actions, orders, slots):
    # Convert the permuted IDs to normalized ranks in the same macro-ID order.
    rank = np.asarray([np.argsort(order[slots]) for order in orders], dtype=float) / len(slots)
    action_distance = cdist(np.tanh(actions), np.tanh(actions), metric="sqeuclidean")
    rank_distance = cdist(rank, rank, metric="cityblock") / len(slots)
    return .55 * np.exp(-action_distance / .55) + .45 * np.exp(-rank_distance / .14)


def probes_for(mode):
    return CANDIDATES if mode == "full_eval" else PROBES


def complete_pool(actions, orders, order, slots, features, seed):
    if len(orders) == CANDIDATES:
        return actions, orders
    kept_actions = list(actions)
    seen = {item.tobytes() for item in orders}
    for retry in range(1, 17):
        more_actions, more_orders = shape_candidates(order, slots, features, [*seed, retry], CANDIDATES)
        for action, candidate in zip(more_actions, more_orders, strict=True):
            key = candidate.tobytes()
            if key not in seen:
                seen.add(key)
                kept_actions.append(action)
                orders.append(candidate)
                if len(orders) == CANDIDATES:
                    return np.asarray(kept_actions), orders
    raise RuntimeError("Could not construct 48 distinct replay orders")


def scene(task):
    mode, search_seed, lane, attempt, stagnant, parent, reference = task
    # Distinct deterministic streams for the eight lanes, shared by all methods.
    scene_seed = search_seed * 100 + lane
    details = {"layout": parent, "attempt": attempt, "stagnant": stagnant}
    states, sets = local.order_context([details], scene_seed, len(parent.order) * 30 // 100, reference)
    chosen, slots, features = sets[0]
    draw_seed = [search_seed, lane, attempt]
    actions, orders = shape_candidates(parent.order, slots, features, draw_seed, CANDIDATES)
    probes = probes_for(mode)
    if mode == "full_eval":
        actions, orders = complete_pool(actions, orders, parent.order, slots, features, draw_seed)
    assert len(orders) >= probes and np.array_equal(orders[0], parent.order)
    mode_order = None
    prior = None
    kernel = None
    if mode == "full_eval":
        mode_order = np.arange(1, len(orders))
    elif mode == "random":
        rng = np.random.default_rng([search_seed, lane, attempt, 71])
        mode_order = rng.permutation(np.arange(1, len(orders)))
    else:
        prior = PRIOR.predict(np.asarray(states[0]["scalars"]), actions)
        if mode == "frozen_prior":
            mode_order = np.argsort(-prior[1:], kind="stable") + 1
        else:
            kernel = candidate_kernel(actions, orders, slots)
    observed, observations = [], []
    scores = []
    best = parent
    for probe in range(probes):
        if probe == 0:
            candidate = 0
        elif mode_order is not None:
            candidate = int(mode_order[probe - 1])
        else:
            candidate = next_ei(prior, kernel, observed, observations)
        order = orders[candidate]
        proposed = Layout(order, parent.weights, parent.xy, parent.angles, parent.score)
        xy, angles, score = local.replay((proposed, chosen))
        scores.append(score)
        observed.append(candidate)
        if mode == "contextual_bo":
            gain = 100 * max(0., parent.score - score) / parent.score if np.isfinite(score) else -.12
            observations.append(gain)
        if score < best.score:
            best = Layout(order, parent.weights, xy, angles, score)
    return best, scores, observed


def new_state(bank):
    return dict(lanes=[dict(layout=x, attempt=0, stagnant=0, restarts=0) for x in bank[:LANES]],
                best=bank[0], history=[bank[0].score], seconds=0.,
                stats=dict(decodes=0, scenes=0, legal=0, accepted=0, beats_original_order=0,
                           changed_order_accepted=0, global_improvements=0, restarts=0))


def run_search(args, bank, output, reference):
    last = output / "state.pkl"
    state = pickle.loads(last.read_bytes()) if last.exists() else new_state(bank)
    stats, lanes = state["stats"], state["lanes"]
    already = state["seconds"]
    started = perf_counter()
    probes = probes_for(args.mode)
    interval = FULL_EQUAL_COST if args.mode == "full_eval" else 4096
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        for limit in sorted({n for n in (interval, args.decodes) if n <= args.decodes}):
            milestone = output / f"budget_{limit}.json"
            if milestone.exists():
                continue
            while stats["decodes"] < limit:
                tasks = [(args.mode, args.seed, i, lane["attempt"], lane["stagnant"],
                          lane["layout"], reference) for i, lane in enumerate(lanes)]
                for i, (lane, (child, scores, _)) in enumerate(zip(lanes, pool.map(scene, tasks), strict=True)):
                    old = lane["layout"]
                    stats["decodes"] += probes
                    stats["scenes"] += 1
                    stats["legal"] += int(np.isfinite(scores).sum())
                    stats["beats_original_order"] += int(child.score < min(old.score, scores[0]))
                    lane["attempt"] += 1
                    lane["stagnant"] += probes
                    state["history"].extend([state["best"].score] * (probes - 1))
                    if child.score < old.score:
                        lane.update(layout=child, stagnant=0)
                        stats["accepted"] += 1
                        stats["changed_order_accepted"] += int(not np.array_equal(child.order, old.order))
                        if child.score < state["best"].score:
                            stats["global_improvements"] += 1
                            state["best"] = child
                    if lane["stagnant"] >= 128 * probes // PROBES:
                        lane["restarts"] += 1
                        lane.update(layout=bank[(i + LANES * lane["restarts"]) % len(bank)], stagnant=0)
                        stats["restarts"] += 1
                    state["history"].append(state["best"].score)
                elapsed = already + perf_counter() - started
                state["seconds"] = elapsed
                if stats["decodes"] % 512 == 0 or stats["decodes"] == limit:
                    atomic_pickle(last, state)
                    progress = dict(stats, best=state["best"].score, seconds=round(elapsed, 2))
                    base.write_json(output / "progress.json", progress)
                    print("PROGRESS", json.dumps(progress), flush=True)
            atomic_pickle(last, state)
            name = "best" if limit == args.decodes else f"checkpoint{limit}"
            record = local.score_snapshot(state["best"], args.seed, output, state["history"], name)
            base.write_json(milestone, dict(record, **stats, seconds=state["seconds"]))
            print("MILESTONE", limit, record["after_lp"], flush=True)
    report = base.read_rows(output / f"budget_{args.decodes}.json")
    assert report["decodes"] == report["evaluations"] == args.decodes
    base.write_json(output / "result.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--mode", choices=MODES, default="contextual_bo")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--decodes", type=int)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    probes = probes_for(args.mode)
    if args.decodes is None:
        args.decodes = FULL_EQUAL_SCENES if args.mode == "full_eval" else 8192
    if args.decodes <= 0 or args.decodes % (probes * LANES):
        parser.error("decodes must be a positive multiple of the batch of replay evaluations")
    local.prepare_runtime()
    bank = make_bank(args.seed)
    local.verify_kernel(bank[0])
    reference = local.starting_layouts(args.seed)[0].score
    global PRIOR
    PRIOR = ContextPrior(EXPERT / "dataset.npz")
    if args.check:
        first_scores = []
        for mode in MODES:
            best, scores, indices = scene((mode, args.seed, 0, 0, 0, bank[0], reference))
            assert len(scores) == len(set(indices)) == probes_for(mode) and indices[0] == 0
            first_scores.append(scores[0])
            local.engine.check_layout(local.engine.adapter, best.xy, best.angles, local.engine.oriented, best.score)
            print(mode, indices, scores, flush=True)
        assert np.all(np.asarray(first_scores) == first_scores[0])
        return
    output = ROOT / f"seed{args.seed}" / args.mode
    output.mkdir(parents=True, exist_ok=True)
    cfg = dict(seed=args.seed, mode=args.mode, decodes=args.decodes, probes=probes, candidate_pool=CANDIDATES,
               initial_best=bank[0].score)
    config_path = output / "config.json"
    if config_path.exists() and base.read_rows(config_path) != cfg:
        raise RuntimeError("Existing run configuration differs")
    base.write_json(config_path, cfg)
    if not (output / "result.json").exists():
        run_search(args, bank, output, reference)


if __name__ == "__main__":
    main()


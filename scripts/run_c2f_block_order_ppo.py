"""Imitate and refine 100-replay ordering decisions on the archival C2F benchmark."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import random
import subprocess
from time import perf_counter

import numpy as np

import learned_order_search as base
import run_local_replay_ppo as local
from run_bayes_order_c2f_refinement_ppo import (
    ARCHIVE, SEEDS, WARM_SCENES, WINDOW, archived_winner, draw_subset, engine, preface,
)
from run_replay_bc_then_ppo import TORCH
from run_single_decode_ppo import Layout, atomic_pickle, digest
from transformer_order_search import request

ROOT = Path("result/c2f_block_order_ppo_adaptec2_20261205")
WEIGHTS = Path("result/learned_order_bayes_c2f_two_phase_20261203/c2f_replay/adaptec2")
BLOCK, CAP, HORIZON = 100, 65000, 8
MODES = ("data", "frozen_single", "frozen_paired", "online")


def global_order(weights):
    return base.weighted_order(weights, local.STATIC, local.CONNECTIONS)


def source_item(row):
    names = {name: i for i, name in enumerate(local.engine.names)}
    folder = Path(row["artifact"])
    order = np.asarray([names[name] for name in base.read_rows(folder / "order.json")])
    short = base.read_rows(WEIGHTS / f"seed{row['seed']}" / "bayes.json")[row["short_trial"] - 1]
    weights = np.asarray(short["weights"])
    assert np.array_equal(global_order(weights), order)
    return order, weights, base.read_rows(folder / "best_trace.json")


def evaluate_block(task):
    parent, order, weights, subsets = task
    incumbent = Layout(order, weights, parent.xy, parent.angles, parent.score)
    history = []
    legal, accepted = 0, 0
    for chosen in subsets:
        xy, angles, score = local.replay((incumbent, chosen))
        legal += int(np.isfinite(score))
        if score < incumbent.score:
            incumbent = Layout(order, weights, xy, angles, score)
            accepted += 1
        history.append(incumbent.score)
    return incumbent, history, legal, accepted


def features(parent, reference, previous, age):
    macros = local.macro_features(parent, reference, 0)
    rank = macros[:, 7]
    relative = np.abs(rank[EDGE_LEFT] - rank[EDGE_RIGHT])
    cross = (rank[EDGE_LEFT] < .2) != (rank[EDGE_RIGHT] < .2)
    return [*macros[:, :9].mean(0).tolist(), *macros[:, :9].std(0).tolist(),
            float(EDGE_WEIGHT @ relative), float(EDGE_WEIGHT @ cross), *parent.weights.tolist(),
            parent.score / reference, *previous, min(age / 30, 1)]


def relative_feedback(parent, keep, candidate):
    return 100 * (keep.score - candidate.score) / parent.score


def proposals(parent, seed):
    rng = np.random.default_rng(seed)
    items = [(np.r_[1., np.zeros(8)], parent.order, parent.weights)]
    seen = {digest(parent.order)}
    for index in range(80):
        radius = (.25, .7, 1.25)[index % 3]
        delta = rng.uniform(-radius, radius, size=8)
        weights = np.clip(parent.weights + .6 * np.tanh(delta), -1, 1)
        order = global_order(weights)
        key = digest(order)
        if key not in seen:
            seen.add(key)
            items.append((np.r_[0., delta], order, weights))
        if len(items) == 7:
            return items
    raise RuntimeError("Could not sample distinct candidate orders")


def archive_states(task):
    row, split, exploration = task
    order, weights, expected = source_item(row)
    if exploration:
        trial = engine.initialize("bayesian_order", order, row["long_seed"], 100)
        initial, rng = trial, trial.rng
        assert initial.score == expected[0]
        start, stop, interval = 0, WARM_SCENES, 300
        previous = [0., 0., 0.]
    else:
        past = preface(order, row["long_seed"], expected)
        initial, rng = past["layout"], past["rng"]
        start, stop, interval = WARM_SCENES, 10500, 1000
        previous = [100 * (expected[start - BLOCK] - initial.score) / expected[0], 1., 0.]
    parent = Layout(order, weights, initial.xy, initial.angles, initial.score)
    reference = expected[0]
    states = [(parent, previous, start // BLOCK)]
    for scene in range(start, stop, BLOCK):
        subsets = [draw_subset(rng, len(order), i) for i in range(scene, scene + BLOCK)]
        child, trace, legal, accepted = evaluate_block((parent, order, weights, subsets))
        assert trace == expected[scene + 1:scene + BLOCK + 1]
        previous = [100 * (parent.score - child.score) / reference, legal / BLOCK, accepted / BLOCK]
        parent = child
        if (scene + BLOCK - start) % interval == 0:
            states.append((parent, previous, (scene + BLOCK) // BLOCK))
    return row["seed"], row["short_trial"], split, reference, states


def label_scene(task):
    seed, trial, index, repeat, split, reference, parent, previous, age = task
    rng = random.Random(f"{seed}:{trial}:{index}:{repeat}:teacher")
    subsets = [draw_subset(rng, len(parent.order), age * BLOCK + i) for i in range(BLOCK)]
    items = proposals(parent, [seed, trial, index, repeat])
    scores = [evaluate_block((parent, order, weights, subsets))[0].score for _, order, weights in items]
    winner = int(np.argmin(scores))
    return features(parent, reference, previous, age), items[winner][0], scores, split


def generate_data(output, workers, exploration=False):
    archive = base.read_rows(ARCHIVE / "results.json")
    forbidden = set()
    for seed in SEEDS:
        winner, order, _ = archived_winner(seed)
        forbidden.add(digest(order))
    sources = []
    for seed in SEEDS:
        candidates = sorted((row for row in archive if row["seed"] == seed), key=lambda r: r["long_lp"])
        found = 0
        for row in candidates:
            if row["evaluations"] < 10500:
                continue
            order, _, _ = source_item(row)
            key = digest(order)
            if key in forbidden:
                continue
            forbidden.add(key)
            sources.append((row, int(found == 2)))
            found += 1
            if found == 3:
                break
        assert found == 3
    cfg = [{"seed": x["seed"], "trial": x["short_trial"], "split": split} for x, split in sources]
    base.write_json(output / "demo_sources.json", cfg)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        parents = list(pool.map(archive_states, [(row, split, exploration) for row, split in sources]))
        print("PARENTS_MATCHED", len(parents), flush=True)
        tasks = []
        for seed, trial, split, reference, states in parents:
            tasks.extend((seed, trial, i, repeat, split, reference, parent, previous, age)
                         for i, (parent, previous, age) in enumerate(states) for repeat in range(2))
        rows = []
        for row in pool.map(label_scene, tasks):
            rows.append(row)
            if len(rows) % 24 == 0:
                print("LABELS", len(rows), len(tasks), flush=True)
    features_out, labels, scores, split = [np.asarray(col) for col in zip(*rows, strict=True)]
    np.savez_compressed(output / "dataset.npz", states=features_out, labels=labels, scores=scores, split=split)
    print("DATASET", len(rows), "decodes", len(rows) * 7 * BLOCK,
          "teacher_changes", int((labels[:, 0] == 0).sum()), flush=True)


def train_item(observation, sample, reward):
    return dict(states=[observation], rewards=[reward], actions=sample["actions"],
                logp=sample["logp"], values=sample["values"],
                expert_actions=[[1., *([0.] * 8)]], expert_weight=[0.])


def run_search(args, output, policies, pool, state, winner):
    matches = ("equal_decodes", "equal_scenes")
    counter = state["stats"]
    training = args.mode == "online"
    checkpoints = state["checkpoints"]
    started = perf_counter()

    def publish(label, converged=False):
        saved = local.score_snapshot(state["layout"], args.seed, output, state["history"], label,
                                     converged=converged)
        saved.update(counter, updates=state["updates"])
        if args.separate_stage:
            saved["stage_updates"] = state["stage_updates"].copy()
        base.write_json(output / f"{label}.json", saved)
        checkpoints.add(label)
        return saved

    reason = None
    while reason is None:
        rollout = []
        stage = "shared"
        if args.separate_stage:
            stage = "exploration" if counter["scenes"] < WARM_SCENES else "refinement"
        policy = policies[stage]
        for _ in range(HORIZON):
            parent = state["layout"]
            observation = {"scalars": features(parent, state["reference"], state["previous"], state["age"])}
            sample_index = (counter["scenes"] - WARM_SCENES) // BLOCK
            sample = request(policy, "sample", states=[observation], sample_index=sample_index)
            action = sample["actions"][0]
            selected_keep = bool(action[0])
            weights = parent.weights if selected_keep else np.clip(parent.weights + .6 * np.tanh(action[1:]), -1, 1)
            order = parent.order if selected_keep else global_order(weights)
            same_order = np.array_equal(order, parent.order)
            paired = args.mode != "frozen_single" and not same_order
            evaluations = BLOCK * (1 + int(paired))
            if matches[0] not in checkpoints and counter["decodes"] + evaluations > winner["evaluations"]:
                publish(matches[0])
            if counter["decodes"] + evaluations > CAP:
                reason = "decode_cap"
                break
            scene = counter["scenes"]
            subsets = [draw_subset(state["rng"], len(parent.order), i) for i in range(scene, scene + BLOCK)]
            if paired:
                keep, proposed = list(pool.map(evaluate_block, [(parent, parent.order, parent.weights, subsets),
                                                                (parent, order, weights, subsets)]))
                branch = proposed if proposed[0].score < keep[0].score else keep
                reward = relative_feedback(parent, keep[0], proposed[0])
                counter["paired_blocks"] += 1
                counter["candidate_wins"] += int(reward > 0)
                counter["late_wins"] += int(reward > 0 and proposed[1][0] >= keep[1][0])
            else:
                branch = evaluate_block((parent, order, weights, subsets))
                reward = 0.0
            child, trace, legal, accepted = branch
            if child.score < parent.score:
                state["layout"] = child
            changed = not np.array_equal(state["layout"].order, parent.order)
            counter["changes_accepted"] += int(changed)
            counter["keep_chosen"] += int(selected_keep)
            counter["scenes"] += BLOCK
            counter["decodes"] += evaluations
            counter["blocks"] += 1
            state["history"].extend(trace)
            state["age"] = 1 if changed else state["age"] + 1
            state["previous"] = [100 * (parent.score - child.score) / state["reference"], legal / BLOCK, accepted / BLOCK]
            if training:
                rollout.append(train_item(observation, sample, reward))
            if matches[0] not in checkpoints and counter["decodes"] == winner["evaluations"]:
                publish(matches[0])
            if matches[1] not in checkpoints and counter["scenes"] == winner["evaluations"]:
                publish(matches[1])
            if args.start_in_exploration and counter["scenes"] == WARM_SCENES:
                base.write_json(output / "exploration_end.json",
                                dict(counter, best=state["layout"].score))
                if args.separate_stage:
                    break
            if counter["scenes"] > WARM_SCENES and (counter["scenes"] - WARM_SCENES) % WINDOW == 0:
                previous = state["history"][-WINDOW - 1]
                gain = (previous - state["layout"].score) / previous
                print("WINDOW", counter["scenes"], gain, flush=True)
                if gain < .005:
                    reason = "converged"
                    break
        if rollout:
            state["updates"] += 1
            if args.separate_stage:
                state["stage_updates"][stage] += 1
                checkpoint = output / f"policy_{stage}_{state['stage_updates'][stage]:04d}.pt"
            else:
                checkpoint = output / f"policy_{state['updates']:04d}.pt"
            request(policy, "update", rollout=rollout, checkpoint=str(checkpoint))
            if stage == "exploration" and counter["scenes"] == WARM_SCENES:
                print("STAGE_SWITCH", counter["scenes"], state["stage_updates"], flush=True)
        atomic_pickle(output / "state.pkl", state)
        if args.separate_stage or counter["blocks"] % HORIZON == 0 or reason:
            summary = dict(counter, best=state["layout"].score, seconds=round(perf_counter() - started, 2))
            base.write_json(output / "progress.json", summary)
            print("PROGRESS", json.dumps(summary), flush=True)
    result = publish("best", reason == "converged")
    result.update(stop_reason=reason, reference=winner, seconds=perf_counter() - started)
    base.write_json(output / "result.json", result)
    print("FINAL", json.dumps(result), flush=True)


def search_entry(args):
    winner, order, trace = archived_winner(args.seed)
    _, weights, _ = source_item(winner)
    name = "online_from_exploration" if args.start_in_exploration else args.mode
    if args.separate_stage:
        name = "online_separate_stage"
    directory = args.output / f"seed{args.seed}" / name
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "result.json").exists():
        return
    checkpoint = directory / "state.pkl"
    if checkpoint.exists():
        state = pickle.loads(checkpoint.read_bytes())
    else:
        if args.start_in_exploration:
            trial = engine.initialize("bayesian_order", order, winner["long_seed"], 100)
            assert trial.score == trace[0], (trial.score, trace[0])
            state = dict(layout=trial, rng=trial.rng, history=[trial.score], updates=0)
            state["previous"] = [0., 0., 0.]
        else:
            state = preface(order, winner["long_seed"], trace)
            gain = 100 * (state["history"][-101] - state["layout"].score) / state["history"][0]
            state["previous"] = [gain, 1., 0.]
        current = state["layout"]
        state["layout"] = Layout(order, weights, current.xy, current.angles, current.score)
        state["reference"] = state["history"][0]
        scenes = len(state["history"]) - 1
        state["age"] = scenes // BLOCK
        state["checkpoints"] = set()
        state["stats"] = dict(scenes=scenes, decodes=scenes, blocks=0, paired_blocks=0,
                              candidate_wins=0, late_wins=0, changes_accepted=0, keep_chosen=0)
        if args.separate_stage:
            state["stage_updates"] = dict(exploration=0, refinement=0)
        atomic_pickle(checkpoint, state)
    matched = 0 if args.start_in_exploration else WARM_SCENES
    assert state["history"][matched] == trace[matched]
    print("MATCHED", args.seed, matched, state["history"][matched], flush=True)
    script = Path(__file__).with_name("block_order_policy.py")
    stages = state["stage_updates"] if args.separate_stage else {"shared": state["updates"]}
    with ProcessPoolExecutor(2, mp_context=mp.get_context("fork")) as pool, ExitStack() as stack:
        pool.submit(len, ()).result()
        policies = {}
        for stage, updates in stages.items():
            prefix = "policy" if stage == "shared" else f"policy_{stage}"
            model_checkpoint = directory / f"{prefix}_{updates:04d}.pt"
            if updates and not model_checkpoint.exists():
                raise RuntimeError(f"Missing prior PPO checkpoint: {model_checkpoint}")
            model_directory = args.output / "exploration" if stage == "exploration" else args.output
            command = [TORCH, "-u", str(script), "--mode", args.mode, "--seed", str(args.seed),
                       "--directory", str(model_directory), "--checkpoint", str(model_checkpoint)]
            policy = stack.enter_context(subprocess.Popen(command, stdin=subprocess.PIPE,
                                                           stdout=subprocess.PIPE, text=True))
            stack.callback(policy.stdin.close)
            print("POLICY", stage, json.loads(policy.stdout.readline()), flush=True)
            policies[stage] = policy
        run_search(args, directory, policies, pool, state, winner)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--start-in-exploration", action="store_true",
                   help="Start online PPO after initialization, before the first replay.")
    p.add_argument("--separate-stage", action="store_true",
                   help="Fit exploration demonstrations or use separate online PPO policies by phase.")
    args = p.parse_args()
    if args.separate_stage and not (args.mode == "data" or args.start_in_exploration):
        p.error("--separate-stage requires --mode data or --start-in-exploration")
    if args.start_in_exploration and args.mode != "online":
        p.error("--start-in-exploration requires --mode online")
    args.output.mkdir(parents=True, exist_ok=True)
    local.prepare_runtime()
    global EDGE_LEFT, EDGE_RIGHT, EDGE_WEIGHT
    EDGE_LEFT, EDGE_RIGHT = np.nonzero(np.triu(local.CONNECTIONS, 1))
    strength = local.CONNECTIONS[EDGE_LEFT, EDGE_RIGHT]
    EDGE_WEIGHT = strength / strength.sum()
    if args.mode == "data":
        directory = args.output / "exploration" if args.separate_stage else args.output
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / "dataset.npz").exists():
            generate_data(directory, args.workers, exploration=args.separate_stage)
        script = Path(__file__).with_name("block_order_policy.py")
        subprocess.run([TORCH, "-u", str(script), "--mode", "fit", "--directory", str(directory)], check=True)
    elif args.seed is not None:
        search_entry(args)
    else:
        p.error("--seed is required for search")


if __name__ == "__main__":
    main()


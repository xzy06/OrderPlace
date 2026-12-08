"""Test grouped PPO in the refinement phase of archival fixed-order C2F runs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import subprocess
from time import perf_counter

import numpy as np

import learned_order_search as base
import placement_order_ea as engine
import run_local_replay_ppo as local
from run_replay_bc_then_ppo import EXPERT, TORCH
from run_replay_group_ppo import relative_rewards
from run_single_decode_ppo import Layout, atomic_pickle
from transformer_order_search import request

ARCHIVE = Path("result/four_orientation_same_seed_long_20261204/c2f_replay/adaptec2")
OUTPUT = Path("result/bayes_order_c2f_refinement_ppo_adaptec2_20261205")
WARM_SCENES, WINDOW, MIN_GAIN = 2500, 5000, .005
DRAWS, HORIZON, CAP = 3, 32, 60000
SEEDS = (913, 914, 915)


def archived_winner(seed):
    rows = base.read_rows(ARCHIVE / "results.json")
    winner = min((row for row in rows if row["seed"] == seed), key=lambda row: row["long_lp"])
    source = Path(winner["artifact"])
    summary = base.read_rows(source / "summary.json")["runs"][0]
    lp = base.read_rows(source / "kim_lp_summary.json")
    assert summary["converged"] and summary["evaluations"] == winner["evaluations"]
    assert lp["before"] == winner["before_lp"] and lp["after"] == winner["long_lp"]
    names = {name: i for i, name in enumerate(engine.names)}
    order = np.array([names[name] for name in base.read_rows(source / "order.json")])
    assert np.array_equal(np.sort(order), np.arange(len(engine.names)))
    return winner, order, base.read_rows(source / "best_trace.json")


def draw_subset(rng, count, scene):
    low, high = (.4, .7) if scene < WARM_SCENES else (.1, .4)
    size = max(1, int(count * rng.uniform(low, high)))
    return np.array(rng.sample(range(count), size))


def preface(order, inner_seed, expected):
    trial = engine.initialize("bayesian_order", order, inner_seed, 100)
    current = Layout(order, np.zeros(8), trial.xy, trial.angles, trial.score)
    assert current.score == expected[0], (current.score, expected[0])
    history = [current.score]
    stagnant = 0
    for scene in range(WARM_SCENES):
        selected = draw_subset(trial.rng, len(order), scene)
        xy, angles, score = local.replay((current, selected))
        if score < current.score:
            current = Layout(order, current.weights, xy, angles, score)
            stagnant = 0
        else:
            stagnant += 1
        assert current.score == expected[scene + 1], (scene + 1, current.score, expected[scene + 1])
        history.append(current.score)
    return dict(layout=current, rng=trial.rng, history=history, updates=0, stagnant=stagnant,
                legal=0, reorder_wins=0, original_wins=0, no_update=0)


def make_record(observation, message, rewards):
    return dict(states=[observation] * DRAWS, actions=[row[0] for row in message["actions"]],
                logp=[row[0] for row in message["logp"]], values=message["values"] * DRAWS,
                rewards=rewards, active=[1] * DRAWS, continuation=[0] * DRAWS)


def summarize_checkpoint(state, seed, output, label, *, stopped=False):
    layout = state["layout"]
    scenes = len(state["history"]) - 1
    report = local.score_snapshot(layout, seed, output, state["history"], label, converged=stopped)
    report.update(scenes=scenes, decodes=WARM_SCENES + 4 * (scenes - WARM_SCENES),
                  reorder_wins=state["reorder_wins"], original_wins=state["original_wins"],
                  no_update=state["no_update"], updates=state["updates"])
    return report


def search(seed, state, archive, output, policy, pool):
    fixed_scenes = archive["evaluations"]
    assert (fixed_scenes - WARM_SCENES) % 4 == 0
    equal_decode = WARM_SCENES + (fixed_scenes - WARM_SCENES) // 4
    marks = {equal_decode: "equal_decodes", fixed_scenes: "equal_scenes"}
    stage_marks = set(range(WARM_SCENES + WINDOW, CAP + 1, WINDOW))
    limits = sorted(set(marks) | stage_marks | {CAP})
    started = perf_counter()
    prefix_score = state["history"][WARM_SCENES]
    def finish_at(count):
        if count in marks:
            mark = marks[count]
            path = output / f"{mark}.json"
            if not path.exists():
                report = summarize_checkpoint(state, seed, output, mark)
                base.write_json(path, report)
                print("CHECKPOINT", mark, report["after_lp"], flush=True)
        if count in stage_marks or count == CAP:
            gain = (state["history"][count - WINDOW] - state["layout"].score) / state["history"][count - WINDOW]
            if gain < MIN_GAIN or count == CAP:
                result = summarize_checkpoint(state, seed, output, "best", stopped=(gain < MIN_GAIN))
                result.update(stop_reason="converged" if gain < MIN_GAIN else "cap", window_gain=gain,
                              reference=archive, warm_best=prefix_score, elapsed=perf_counter() - started)
                base.write_json(output / "result.json", result)
                print("FINAL", json.dumps(result), flush=True)
                return True
        return False

    if finish_at(len(state["history"]) - 1):
        return
    while len(state["history"]) - 1 < CAP:
        current_scenes = len(state["history"]) - 1
        next_stop = min(mark for mark in limits if mark > current_scenes)
        rollout = []
        for _ in range(min(HORIZON, next_stop - current_scenes)):
            scene = len(state["history"]) - 1
            parent = state["layout"]
            chosen = draw_subset(state["rng"], len(parent.order), scene)
            xy = parent.xy[chosen]
            medoid = chosen[np.square(xy - xy.mean(axis=0)).sum(axis=1).argmin()]
            observation, (_, slots, features) = local.order_context_for(
                parent, chosen, medoid, prefix_score, state["stagnant"])
            sample = request(policy, "sample", states=[observation], draws=DRAWS, sample_index=scene)
            orders = [parent.order, *(local.update_replay_order(parent.order, slots, features, row[0])
                                      for row in sample["actions"])]
            proposals = [Layout(order, parent.weights, parent.xy, parent.angles, parent.score) for order in orders]
            outcomes = list(pool.map(local.replay, [(item, chosen) for item in proposals]))
            scores = [item[2] for item in outcomes]
            rollout.append(make_record(observation, sample, relative_rewards(parent.score, scores, prefix_score)))
            state["legal"] += int(np.isfinite(scores).sum())
            winner = int(np.argmin(scores))
            if scores[winner] < parent.score:
                placed, angles, score = outcomes[winner]
                state["layout"] = Layout(orders[winner], parent.weights, placed, angles, score)
                state["stagnant"] = 0
                state["reorder_wins"] += int(winner != 0)
                state["original_wins"] += int(winner == 0)
            else:
                state["no_update"] += 1
                state["stagnant"] += 1
            state["history"].append(state["layout"].score)
        state["updates"] += 1
        checkpoint = output / f"policy_{state['updates']:04d}.pt"
        request(policy, "update", rollout=rollout, bootstrap=[0.] * DRAWS, checkpoint=str(checkpoint))
        atomic_pickle(output / "state.pkl", state)
        count = len(state["history"]) - 1
        if state["updates"] % 16 == 0 or count == next_stop:
            progress = dict(scenes=count, decodes=WARM_SCENES + 4 * (count - WARM_SCENES),
                            best=state["layout"].score, reorder_wins=state["reorder_wins"],
                            elapsed=round(perf_counter() - started, 2))
            base.write_json(output / "progress.json", progress)
            print("PROGRESS", json.dumps(progress), flush=True)
        if finish_at(count):
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    local.prepare_runtime()
    winner, order, trace = archived_winner(args.seed)
    output = OUTPUT / f"seed{args.seed}"
    if args.check:
        state = preface(order, winner["long_seed"], trace)
        print("MATCHED", args.seed, state["history"][0], state["layout"].score, WARM_SCENES, flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        return
    path = output / "state.pkl"
    state = pickle.loads(path.read_bytes()) if path.exists() else preface(order, winner["long_seed"], trace)
    assert state["history"][:WARM_SCENES + 1] == trace[:WARM_SCENES + 1]
    atomic_pickle(path, state)
    print("MATCHED", args.seed, state["history"][0], state["history"][WARM_SCENES], WARM_SCENES, flush=True)
    checkpoint = output / f"policy_{state['updates']:04d}.pt"
    if state["updates"] and not checkpoint.is_file():
        raise RuntimeError("Missing PPO checkpoint")
    script = Path(__file__).with_name("replay_bc_online_policy.py")
    command = [TORCH, "-u", str(script), "--mode", "online", "--seed", str(args.seed),
               "--archive", str(EXPERT / "models.pt"), "--checkpoint", str(checkpoint)]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        pool.submit(len, ()).result()
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as policy:
            print("POLICY", json.loads(policy.stdout.readline()), flush=True)
            try:
                search(args.seed, state, winner, output, policy, pool)
            finally:
                policy.stdin.close()


if __name__ == "__main__":
    main()


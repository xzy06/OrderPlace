"""Compare frozen and online grouped PPO against single-replay unchanged order."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import multiprocessing as mp
from pathlib import Path
import pickle
from shutil import copy2
import subprocess
from time import perf_counter

import numpy as np

import learned_order_search as base
import run_local_replay_ppo as local
from run_replay_bc_then_ppo import EXPERT, SEEDS, TORCH, make_bank
from run_single_decode_ppo import ELITE_LANES, Layout, atomic_pickle, digest, save_elite, select_elite
from transformer_order_search import request

OUTPUT = Path("result/replay_group_ppo_adaptec2_20261204")
TEACHER_MODES = ("teacher_ppo", "teacher_imitation")
MODES = ("keep", "frozen", "online", *TEACHER_MODES)
DRAWS, LANES, HORIZON = 3, 8, 4
RESUME_FROM, CONVERGENCE_WINDOW = 8192, 5120
FIRST_LONG_CHECK = RESUME_FROM + 2 * CONVERGENCE_WINDOW
MIN_GAIN = .005
SCENE_WINDOW, STAGNANT_SCENES = 1280, 128
RATIO_PHASES = ("high60", "keep60", "switch30")
FOLLOWUP_DECODES = 10240


def relative_rewards(parent, scores, reference):
    gains = [max(0.0, parent - score) for score in scores]
    return [100 * (gain - gains[0]) / reference for gain in gains[1:]]


def teacher_feedback(parent, scores, reference):
    gains = np.maximum(0., parent - np.asarray(scores))
    teacher = int(np.argmax(gains[:3]))
    reward = float(100 * (gains[3] - gains[teacher]) / reference)
    weight = min(1., -reward / .1) if reward < -.02 else 0.
    return reward, teacher, weight


def evaluate_group(task):
    parent, chosen, orders = task
    scores = []
    winner = parent
    winner_index = -1
    for i, order in enumerate(orders):
        candidate = Layout(order, parent.weights, parent.xy, parent.angles, parent.score)
        xy, angles, score = local.replay((candidate, chosen))
        scores.append(score)
        if score < winner.score:
            winner = Layout(order, parent.weights, xy, angles, score)
            winner_index = i
    unique = len({digest(order) for order in orders})
    return winner, scores, winner_index, unique


def make_state(bank):
    return dict(lanes=[dict(layout=item, attempt=0, stagnant=0, restarts=0) for item in bank[:LANES]],
                stats=dict(decodes=0, scenes=0, legal=0, accepted=0, groups_beating_keep=0,
                           reorders_winning=0, unchanged_winning=0, original_retained=0,
                           distinct_orders=0, candidates_beating_keep=0, restarts=0, global_improvements=0),
                best=bank[0], history=[bank[0].score], seconds=0.0, updates=0)


def train_record(observations, samples, rewards):
    # Counterfactual siblings share the state but do not share a future trajectory.
    return dict(states=observations * DRAWS,
                actions=[a for draw in samples["actions"] for a in draw],
                logp=[p for draw in samples["logp"] for p in draw],
                values=samples["values"] * DRAWS,
                rewards=np.asarray(rewards).T.ravel().tolist(),
                active=[1] * (LANES * DRAWS), continuation=[0] * (LANES * DRAWS))


def initialize_elite_branch(state, samples_per_scene=1):
    archive = {}
    lanes = state["lanes"]
    for layout in [state["best"], *(lane["layout"] for lane in lanes)]:
        save_elite(archive, layout)
    state["elite_archive"] = archive
    occupied = {digest(lane["layout"].xy, lane["layout"].angles) for lane in lanes[ELITE_LANES:]}
    candidates = sorted((layout for key, layout in archive.items() if key not in occupied),
                        key=lambda layout: layout.score)
    assert len(candidates) >= ELITE_LANES
    for lane, layout in zip(lanes[:ELITE_LANES], candidates[:ELITE_LANES], strict=True):
        lane.update(layout=layout, stagnant=0, elite_source=True)
    for lane in lanes[ELITE_LANES:]:
        lane["stagnant"] //= samples_per_scene
    state["stats"].update(elite_initial=ELITE_LANES, elite_restarts=0, elite_accepted=0,
                          elite_global_improvements=0)


def elite_extension_schedule(samples_per_scene):
    window = SCENE_WINDOW * samples_per_scene
    return RESUME_FROM + 2 * window, window


def extension_milestones(maximum, first=FIRST_LONG_CHECK, window=CONVERGENCE_WINDOW):
    checks = range(first, maximum + 1, window)
    return sorted({*checks, maximum})


def recent_gain(history, count, window=CONVERGENCE_WINDOW):
    previous = history[count - window]
    return (previous - history[count]) / previous


def search(args, bank, state, output, pool, policy):
    reference = local.starting_layouts(args.seed)[0].score
    count = len(bank[0].order) * args.replay_percent // 100
    lanes, total = state["lanes"], state["stats"]
    from_time = perf_counter()
    previous_seconds = state["seconds"]
    with_teacher = args.mode in TEACHER_MODES
    training = args.mode == "online" or with_teacher
    samples_per_scene = 1 if args.mode == "keep" else DRAWS + 1
    if args.elite_restarts:
        first_check, convergence_window = elite_extension_schedule(samples_per_scene)
    else:
        first_check, convergence_window = FIRST_LONG_CHECK, CONVERGENCE_WINDOW
    fixed_followup = args.phase in {"keep60", "switch30"}
    if fixed_followup:
        limits = [args.budget]
    elif args.extend:
        limits = extension_milestones(args.budget, first_check, convergence_window)
    else:
        limits = sorted({x for x in (4096, args.budget) if x <= args.budget})
    for limit in limits:
        milestone = output / f"budget_{limit}.json"
        if milestone.exists():
            stored = base.read_rows(milestone)
            if stored.get("stop_reason") is not None:
                return stored
            continue
        while total["decodes"] < limit:
            rollout = []
            for _ in range(HORIZON):
                observations, details = local.order_context(lanes, args.seed, count, reference)
                proposal = (request(policy, "sample", states=observations, draws=DRAWS,
                                    sample_index=total["scenes"] // LANES) if policy is not None else None)
                tasks, expert_options = [], []
                for i, (lane, (chosen, slots, features)) in enumerate(zip(lanes, details, strict=True)):
                    parent = lane["layout"]
                    orders = [parent.order]
                    if with_teacher:
                        generator = np.random.default_rng([args.seed, i, lane["attempt"], 407])
                        exploratory = [generator.uniform(-scale, scale, size=8) for scale in (.2, 1.)]
                        expert_options.append([[1.] + [0.] * 8, *[[0., *action] for action in exploratory]])
                        orders.extend(local.update_replay_order(parent.order, slots, features, action)
                                      for action in exploratory)
                        action = proposal["actions"][i]
                        orders.append(parent.order if action[0] else
                                      local.update_replay_order(parent.order, slots, features, action[1:]))
                        total["ppo_keep_actions"] += int(action[0])
                    elif proposal is not None:
                        orders.extend(local.update_replay_order(parent.order, slots, features, draw[i])
                                      for draw in proposal["actions"])
                    tasks.append((parent, chosen, orders))
                rewards, expert_actions, expert_weights = [], [], []
                for i, (lane, result) in enumerate(zip(lanes, pool.map(evaluate_group, tasks), strict=True)):
                    best, scores, winner_index, distinct = result
                    parent = lane["layout"]
                    relative = relative_rewards(parent.score, scores, reference)
                    if with_teacher:
                        reward, teacher, weight = teacher_feedback(parent.score, scores, reference)
                        rewards.append(reward)
                        expert_actions.append(expert_options[i][teacher])
                        expert_weights.append(weight)
                        total["ppo_beats_teacher"] += int(reward > 0)
                        total["teacher_beats_ppo"] += int(reward < 0)
                        total["imitation_examples"] += int(weight > 0)
                    else:
                        rewards.append(relative)
                    total["decodes"] += samples_per_scene
                    total["scenes"] += 1
                    total["legal"] += int(np.isfinite(scores).sum())
                    total["distinct_orders"] += distinct
                    total["groups_beating_keep"] += int(any(value > 0 for value in relative))
                    total["candidates_beating_keep"] += sum(value > 0 for value in relative)
                    total["original_retained"] += int(winner_index < 0)
                    lane["attempt"] += 1
                    lane["stagnant"] += 1 if args.elite_restarts else samples_per_scene
                    state["history"].extend([state["best"].score] * (samples_per_scene - 1))
                    if winner_index >= 0:
                        total["accepted"] += 1
                        total["reorders_winning"] += int(winner_index > 0)
                        total["unchanged_winning"] += int(winner_index == 0)
                        lane.update(layout=best, stagnant=0)
                        if args.elite_restarts:
                            save_elite(state["elite_archive"], best)
                            total["elite_accepted"] += int(lane.get("elite_source", False))
                        if best.score < state["best"].score:
                            total["global_improvements"] += 1
                            if args.elite_restarts:
                                total["elite_global_improvements"] += int(lane.get("elite_source", False))
                            state["best"] = best
                    if lane["stagnant"] >= STAGNANT_SCENES:
                        layout = None
                        if args.elite_restarts and i < ELITE_LANES:
                            layout = select_elite(state["elite_archive"], lanes, i, lane["restarts"])
                        lane["restarts"] += 1
                        if args.elite_restarts:
                            lane["elite_source"] = layout is not None
                            total["elite_restarts"] += int(layout is not None)
                        if layout is None:
                            layout = bank[(i + LANES * lane["restarts"]) % len(bank)]
                        lane.update(layout=layout, stagnant=0)
                        total["restarts"] += 1
                    state["history"].append(state["best"].score)
                if with_teacher:
                    rollout.append(dict(states=observations, rewards=rewards, expert_actions=expert_actions,
                                        expert_weight=expert_weights, **proposal))
                elif training:
                    rollout.append(train_record(observations, proposal, rewards))
                if total["decodes"] == limit:
                    break
            state["updates"] += 1
            optimizer = {}
            if training:
                checkpoint = output / f"policy_{state['updates']:04d}.pt"
                optimizer = request(policy, "update", rollout=rollout, bootstrap=[0.] * (LANES * DRAWS),
                                    checkpoint=str(checkpoint))
            state["seconds"] = previous_seconds + perf_counter() - from_time
            atomic_pickle(output / "state.pkl", state)
            stats = dict(total, best=state["best"].score, seconds=round(state["seconds"], 2), **optimizer)
            base.write_json(output / "progress.json", stats)
            if state["updates"] % 4 == 0 or total["decodes"] == limit:
                print("PROGRESS", json.dumps(stats), flush=True)
        gain = None
        if args.extend and not fixed_followup and (limit - first_check) % convergence_window == 0:
            gain = recent_gain(state["history"], limit, convergence_window)
        stop = "converged" if gain is not None and gain < MIN_GAIN else None
        if stop is None and limit == args.budget:
            stop = "decode_cap"
        label = "best" if stop is not None else f"checkpoint{limit}"
        report = local.score_snapshot(state["best"], args.seed, output, state["history"], label,
                                      converged=(stop == "converged"))
        report.update(total, seconds=state["seconds"], updates=state["updates"],
                      window_gain=gain, stop_reason=stop, converged=(stop == "converged"))
        base.write_json(milestone, report)
        print("MILESTONE", limit, report["after_lp"], gain, stop, flush=True)
        if stop is not None:
            return report
    raise RuntimeError("No final search checkpoint")


def ratio_phase(seed_root, phase):
    root = seed_root / "ratio_schedule"
    if phase == "high60":
        return seed_root / "online", root / phase, 60, None
    if phase == "keep60":
        return root / "high60", root / phase, 60, None
    if phase == "switch30":
        return root / "high60", root / phase, 30, seed_root / "long_elite" / "online"
    raise ValueError(phase)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--elite-restarts", action="store_true")
    parser.add_argument("--phase", choices=RATIO_PHASES)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.phase and not (args.extend and args.elite_restarts and args.mode == "online"):
        parser.error("ratio phases require an online extension with elite restarts")
    seed_root = args.output / f"seed{args.seed}"
    fixed_followup = args.phase in {"keep60", "switch30"}
    if args.phase:
        source, output, args.replay_percent, policy_source = ratio_phase(seed_root, args.phase)
    else:
        args.replay_percent, policy_source = 30, None
        source = seed_root / args.mode
        if args.elite_restarts:
            output = seed_root / "long_elite" / args.mode
        else:
            output = seed_root / "long" / args.mode if args.extend else source
    resume_decodes = RESUME_FROM
    if fixed_followup:
        high_result = base.read_rows(source / "result.json")
        if not high_result.get("converged"):
            parser.error("follow-up requires a converged 60 percent checkpoint")
        resume_decodes = high_result["decodes"]
        if args.budget is None:
            args.budget = resume_decodes + FOLLOWUP_DECODES
        elif args.budget <= resume_decodes:
            parser.error("follow-up budget must exceed the high-ratio checkpoint")
    if args.budget is None:
        args.budget = 65536 if args.extend else RESUME_FROM
    if args.elite_restarts and (not args.extend or args.mode not in {"keep", "online"}):
        parser.error("--elite-restarts requires a keep or online extension")
    samples_per_scene = 1 if args.mode == "keep" else DRAWS + 1
    first_check, window = (elite_extension_schedule(samples_per_scene) if args.elite_restarts else
                           (FIRST_LONG_CHECK, CONVERGENCE_WINDOW))
    if args.extend and (args.mode not in {"online", "teacher_ppo"} and not args.elite_restarts
                        or args.budget < first_check):
        parser.error("extension requires a compatible mode and budget through the first convergence check")
    if args.budget <= 0 or args.budget % (LANES * (DRAWS + 1)):
        parser.error("budget must be a positive multiple of the grouped decode count")
    local.prepare_runtime()
    bank = make_bank(args.seed)
    local.verify_kernel(bank[0])
    output.mkdir(parents=True, exist_ok=True)
    end = output / "result.json"
    configuration = dict(mode=args.mode, seed=args.seed, budget=args.budget, workers=args.workers,
                         draws=0 if args.mode == "keep" else DRAWS, replay_percent=args.replay_percent,
                         initial_best=bank[0].score)
    if args.extend:
        configuration.update(resume_from=resume_decodes, first_check=None if fixed_followup else first_check,
                             window=window, minimum_gain=MIN_GAIN)
    if args.phase:
        configuration.update(phase=args.phase, checkpoint_source=str(source),
                             policy_source=str(policy_source) if policy_source else str(source))
    if args.elite_restarts:
        configuration.update(elite_lanes=ELITE_LANES, stagnant_scenes=STAGNANT_SCENES,
                             convergence_window_scenes=SCENE_WINDOW)
    config = output / "config.json"
    if config.exists() and base.read_rows(config) != configuration:
        raise RuntimeError("Existing experiment configuration differs")
    base.write_json(config, configuration)
    if end.exists():
        return
    path = output / "state.pkl"
    if args.extend and not path.exists():
        original = base.read_rows(source / "result.json")
        saved = pickle.loads((source / "state.pkl").read_bytes())
        assert original["decodes"] == saved["stats"]["decodes"] == resume_decodes
        assert original["final_hpwl"] == saved["best"].score and len(saved["history"]) == resume_decodes + 1
        if args.mode != "keep":
            policy_name = f"policy_{saved['updates']:04d}.pt"
            if policy_source:
                low_result = base.read_rows(policy_source / "result.json")
                source_policy = policy_source / f"policy_{low_result['updates']:04d}.pt"
            else:
                source_policy = source / policy_name
            copy2(source_policy, output / policy_name)
            print("POLICY_RESUMED", str(source_policy), flush=True)
        if args.elite_restarts and not fixed_followup:
            initialize_elite_branch(saved, samples_per_scene)
        saved["seconds"] = 0.0
        atomic_pickle(path, saved)
        print("RESUMED", saved["stats"], "updates", saved["updates"], flush=True)
    state = pickle.loads(path.read_bytes()) if path.exists() else make_state(bank)
    if args.mode in TEACHER_MODES:
        for name in ("ppo_keep_actions", "ppo_beats_teacher", "teacher_beats_ppo", "imitation_examples"):
            state["stats"].setdefault(name, 0)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        pool.submit(len, ()).result()
        context = nullcontext(None)
        if args.mode != "keep":
            with_teacher = args.mode in TEACHER_MODES
            policy_script = Path(__file__).with_name(
                "replay_teacher_ppo_policy.py" if with_teacher else "replay_bc_online_policy.py")
            checkpoint = output / f"policy_{state['updates']:04d}.pt"
            if (args.mode == "online" or with_teacher) and state["updates"] and not checkpoint.is_file():
                raise RuntimeError("Missing PPO checkpoint")
            flags = ["--seed", str(args.seed), "--archive", str(EXPERT / "models.pt"),
                     "--checkpoint", str(checkpoint)]
            if with_teacher:
                if args.mode == "teacher_imitation":
                    flags.append("--imitate")
            else:
                flags.extend(("--mode", "online" if args.mode == "online" else "frozen_sample"))
            context = subprocess.Popen([TORCH, "-u", str(policy_script), *flags], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, text=True)
        with context as policy:
            if policy is not None:
                print("POLICY", json.loads(policy.stdout.readline()), flush=True)
            try:
                result = search(args, bank, state, output, pool, policy)
            finally:
                if policy is not None:
                    policy.stdin.close()
    assert result["decodes"] == result["evaluations"] <= args.budget
    assert result["stop_reason"] in {"converged", "decode_cap"}
    base.write_json(end, result)
    print("FINAL", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()


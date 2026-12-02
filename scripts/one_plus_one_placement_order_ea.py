"""Independent, checkpointed (1+1) placement-order evolution on the lab server."""
import argparse
import csv
import json
import multiprocessing as mp
import pickle
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

from batch_placement_order_ea import atomic_write
import placement_order_ea as engine
from refine_orientation_order import prepare_refiner

INNER_SEED = 2026
INITIALIZATIONS = 100
INNER_EA = 100
SCORING = "100init_100ea_kim_lp_ipm_transitive"


@dataclass
class Evaluation:
    trial: engine.Trial
    refined_xy: np.ndarray | None = None
    lp: dict | None = None

    @property
    def score(self):
        return self.lp["after"] if self.lp is not None else np.inf


def evaluate(order, name):
    trial = engine.initialize(name, order, INNER_SEED, INITIALIZATIONS)
    engine.advance((trial, INNER_EA, False))
    if not np.isfinite(trial.score):
        return Evaluation(trial)
    assert trial.attempts == INNER_EA
    refined_xy, metrics = refine(trial.xy * engine.step, trial.angles, trial.score)
    return Evaluation(trial, refined_xy, metrics)


def accepted(parent, child):
    return child.score < parent.score


def initial_trial(order, name, rng, origin, fallback):
    actual_origin = origin
    for attempt in range(1, 13):
        result = evaluate(order, name)
        if np.isfinite(result.score):
            return result, attempt, actual_origin
        if origin == "random" and attempt < 4:
            order = np.asarray(rng.sample(list(order), len(order)), dtype=order.dtype)
        elif attempt < 12:
            actual_origin = "rule_mutation_fallback"
            order, _ = engine.mutate_order(fallback, rng)
    raise RuntimeError(f"{name} found no legal layout in 12 starting orders")


def start_orders(bases, seed):
    rng = random.Random(seed)
    seen = {tuple(order) for _, order in bases}
    starts = [(order, "rule", name) for name,order in bases]
    for k in range(20 - len(starts)):
        name, order = bases[k % len(bases)]
        child, _ = engine.distinct_child(order, rng, seen, wide=k%5==0)
        starts.append((child, "rule_mutation", name))
    order = bases[0][1]
    for _ in range(4):
        perm = np.array(rng.sample(list(order), len(order)), dtype=order.dtype)
        assert tuple(perm) not in seen
        seen.add(tuple(perm))
        starts.append((perm, "random", None))
    return starts


def write_json(path, data):
    atomic_write(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def save_state(folder, state):
    atomic_write(folder/"checkpoint.pkl", pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL))


def save_layout(path, xy, angles):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("macro", "x", "y", "orientation_degrees"))
        writer.writerows((name, f"{x:g}", f"{y:g}", int(angle)*90)
                         for name, (x, y), angle in zip(engine.names, xy, angles, strict=True))
    temporary.replace(path)


def progress(state):
    rows = state["rows"]
    best = state["best"]
    initial = state["initial"]
    valid = sum(row[2] for row in rows)
    n = len(rows)
    accepted_count = sum(row[3] for row in rows)
    return dict(name=state["name"], origin=state["origin"], source_rule=state["source_rule"],
                outer_seed=state["outer_seed"], initial_order_attempts=state["initial_attempts"],
                evaluations=n, initial_hpwl=initial, best_hpwl=best.score,
                initial_before_lp=state["initial_before_lp"], best_before_lp=best.trial.score,
                score_metric=SCORING,
                reduction_pct=100*(initial-best.score)/initial,
                accepted=accepted_count, invalid=n-valid,
                acceptance_rate=accepted_count/n if n else None,
                mean_evaluation_seconds=mean(row[-1] for row in rows) if n else None)


def run_trajectory(task):
    dataset, root, index, order, origin, source_rule, seed, limit, fallback = task
    name = f"trajectory_{index:02d}"
    folder = root/name
    folder.mkdir(exist_ok=True)
    config = (dataset, index, origin, source_rule, seed, limit, INNER_SEED, INITIALIZATIONS, INNER_EA, SCORING)
    checkpoint = folder/"checkpoint.pkl"
    if checkpoint.exists():
        state = pickle.loads(checkpoint.read_bytes())
        if state["config"] != config:
            raise ValueError(f"Configuration mismatch in {name}")
    else:
        rng = random.Random(seed)
        trial, attempts, actual_origin = initial_trial(order, name, rng, origin, fallback)
        state = dict(config=config, name=name, origin=actual_origin, source_rule=source_rule,
                     outer_seed=seed, initial_attempts=attempts,
                     initial=trial.score, initial_before_lp=trial.trial.score,
                     best=trial, rng=rng, rows=[], seen={tuple(trial.trial.order)})
        write_json(folder/"initial_order.json", [engine.names[i] for i in trial.trial.order])
        save_state(folder,state)
        write_json(folder/"progress.json",progress(state))
        print(f"INITIAL {name} {origin} {trial.score:g} after {attempts} starting order(s)",flush=True)
    for attempt in range(len(state["rows"])+1,limit+1):
        tick = perf_counter()
        parent = state["best"]
        rng = state["rng"]
        order, mode = engine.distinct_child(parent.trial.order, rng, state["seen"], wide=rng.random()<.2)
        child = evaluate(order, name)
        legal = bool(np.isfinite(child.score))
        keep = accepted(parent, child)
        if keep:
            state["best"] = child
        elapsed = perf_counter()-tick
        state["rows"].append((attempt, mode, legal, keep, child.score if legal else None,
                              state["best"].score, child.trial.score if legal else None,
                              state["best"].trial.score, child.lp["seconds"] if legal else None, elapsed))
        save_state(folder,state)
        if attempt<=2 or attempt%10==0 or attempt==limit:
            metric=progress(state)
            write_json(folder/"progress.json",metric)
            print(f"STEP {name} {attempt}/{limit} current={state['best'].score:g} "
                  f"accepted={metric['accepted']} last_s={elapsed:.2f}",flush=True)
    best = state["best"]
    trial = best.trial
    engine.check_layout(engine.adapter, trial.xy, trial.angles, engine.oriented, trial.score)
    write_json(folder/"best_order.json",[engine.names[i] for i in trial.order])
    save_layout(folder/"best_layout_before_lp.csv", trial.xy * engine.step, trial.angles)
    save_layout(folder/"best_layout.csv", best.refined_xy, trial.angles)
    write_json(folder/"kim_lp_summary.json", best.lp)
    trace=folder/"history.csv.tmp"
    with trace.open("w",newline="") as handle:
        writer=csv.writer(handle)
        writer.writerow(("attempt","mutation","legal","accepted","candidate_hpwl","best_hpwl",
                         "candidate_before_lp","best_before_lp","lp_seconds","seconds"))
        writer.writerows(state["rows"])
    trace.replace(folder/"history.csv")
    metric=progress(state)
    write_json(folder/"complete.json",metric)
    return metric


def aggregate(rows):
    groups={}
    for key in ("rule","rule_mutation","random","rule_mutation_fallback","all"):
        part=[r for r in rows if key=="all" or r["origin"]==key]
        if part:
            groups[key]=dict(trajectories=len(part), best=min(r["best_hpwl"] for r in part),
                             mean_final_hpwl=mean(r["best_hpwl"] for r in part),
                             median_reduction_pct=median(r["reduction_pct"] for r in part),
                             acceptance_rate=sum(r["accepted"] for r in part)/sum(r["evaluations"] for r in part),
                             invalid=sum(r["invalid"] for r in part))
    return groups


def main():
    global refine
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=("adaptec1","adaptec2"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=1000)
    parser.add_argument("--seed",type=int,default=913)
    parser.add_argument("--workers",type=int,default=24)
    parser.add_argument("--kernel-dir",type=Path,default=Path("prior-kernels"))
    args=parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=True)
    bases=list(engine.prepare(args.kernel_dir,args.dataset,4).items())
    refine = prepare_refiner(args.dataset, engine.names, engine.grid * engine.step,
                             args.kernel_dir / "kim_lp_reference.py")
    starts=start_orders(bases,args.seed)
    tasks=[(args.dataset,root,k,order,origin,rule,args.seed*100+k,args.steps,bases[0][1])
           for k,(order,origin,rule) in enumerate(starts,1)]
    write_json(root/"config.json",dict(dataset=args.dataset,orientations=4,inner_seed=INNER_SEED,
              initializations=INITIALIZATIONS,inner_ea=INNER_EA,steps=args.steps, seed=args.seed,
              scoring=SCORING, lp_solver="highs-ipm", transitive_reduction=True,
              trajectories=len(tasks),random_starts=4))
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context("fork")) as pool:
        rows=list(pool.map(run_trajectory,tasks))
    assert len(rows)==24 and all(r["evaluations"]==args.steps for r in rows)
    write_json(root/"results.json",dict(dataset=args.dataset,trajectories=rows,groups=aggregate(rows)))
    print("COMPLETE",args.dataset,flush=True)


if __name__=="__main__":
    main()

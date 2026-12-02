"""Run a locally competing, two-seed OrderPlace search on the lab server."""
import argparse
import json
import multiprocessing as mp
import pickle
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

import batch_placement_order_ea as batch
import placement_order_ea as engine

SEARCH_SEEDS = (2026, 2030)
TEST_SEEDS = (2031, 2032, 2033)
PREFIX = 64
CAPACITY = 24


def distance(order_a, order_b):
    """Weight front membership and precedence equally within the first 64."""
    a, b = order_a[:PREFIX], order_b[:PREFIX]
    rank = {int(value): i for i, value in enumerate(b)}
    positions = np.array([rank[int(value)] for value in a if int(value) in rank])
    common = len(positions)
    inversions = np.count_nonzero(np.triu(positions[:, None] > positions[None, :], 1))
    return (PREFIX - common) / PREFIX + inversions / (PREFIX * (PREFIX - 1) / 2)


def keep_local(population, child, scores):
    if len(population) < CAPACITY:
        population.append(child)
        return True
    neighbors = sorted(population, key=lambda trial: (distance(trial.order, child.order), trial.name))[:3]
    weakest = max(neighbors, key=lambda trial: (scores[trial.name], trial.name))
    if scores[child.name] >= scores[weakest.name]:
        return False
    population[population.index(weakest)] = child
    return True


def layout_key(trial):
    return trial.xy.tobytes(), trial.angles.tobytes()


def second_seed(trial):
    return engine.advance((engine.initialize(trial.name, trial.order, SEARCH_SEEDS[1], 100), 750, False))


def promote(pool, state, initial=False):
    shortlist = sorted(state["pending"], key=lambda trial: (trial.score, trial.name))[:24 if initial else 12]
    distinct = []
    for trial in shortlist:
        if any(trial.score == other.score and layout_key(trial) == layout_key(other)
               and distance(trial.order, other.order) <= 0.03125 for other in distinct):
            continue
        distinct.append(trial)
    ranked_slots, exploration_slots = (8, 7) if initial else (2, 1)
    chosen, remaining = distinct[:ranked_slots], distinct[ranked_slots:]
    for _ in range(min(exploration_slots, len(remaining))):
        reference = chosen + state["population"]
        novel = max(remaining, key=lambda trial: min(
            distance(trial.order, other.order) for other in reference))
        chosen.append(novel)
        remaining.remove(novel)
    first = pool.map(engine.advance, [(trial, 750, False) for trial in chosen])
    second = pool.map(second_seed, chosen)
    for a, b in zip(first, second, strict=True):
        if not np.isfinite(b.score):
            print("SECOND SEED WITHOUT A LEGAL LAYOUT", a.name, flush=True)
            continue
        state["promoted"][a.name] = a
        state["second"][a.name] = b
        state["scores"][a.name] = (
            a.score / state["baseline"].score + b.score / state["second_baseline"].score
        ) / 2
        if a.name != state["baseline"].name:
            kept = keep_local(state["population"], a, state["scores"])
            next(row for row in state["log"] if row[0] == a.name)[5] = int(kept)
            print(f"PROMOTE {a.name} {a.score:g} {b.score:g} score={state['scores'][a.name]:.6f} kept={kept}",
                  flush=True)
    state["pending"].clear()


def select_finalists(state, baseline):
    ranked = sorted((t for t in state["promoted"].values() if t.name != baseline.name),
                    key=lambda t: (state["scores"][t.name], t.name))
    selected = []
    while ranked and len(selected) < 3:
        candidate = ranked.pop(0)
        if any(layout_key(candidate) == layout_key(other) and
               layout_key(state["second"][candidate.name]) == layout_key(state["second"][other.name])
               for other in selected):
            continue
        selected.append(candidate)
    if not selected:
        raise RuntimeError("No valid finalists")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("adaptec1", "adaptec2"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offspring", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=40000)
    parser.add_argument("--kernel-dir", type=Path, default=Path("prior-kernels"))
    parser.add_argument("--verify-resume", action="store_true")
    args = parser.parse_args()
    args.orientations, args.kim_lp = 4, True
    config = dict(dataset=args.dataset, outer_seed=args.seed, offspring=args.offspring,
                  limit=args.limit, search_seeds=SEARCH_SEEDS, test_seeds=TEST_SEEDS)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "checkpoint.pkl"
    if args.verify_resume:
        state = pickle.loads(checkpoint.read_bytes())
        assert state["config"] == config
        assert 0 < state["generated"] <= args.offspring
        assert len(state["log"]) == 24 + state["generated"]
        assert state["population"] and len(state["population"]) <= CAPACITY
        assert all(state["second"][t.name].attempts == t.attempts == 750 for t in state["population"])
        rng = state["rng"]
        assert 0 <= rng.random() < 1
        print(f"Verified checkpoint at {state['generated']} candidates and complete parent state")
        return
    bases = list(engine.prepare(args.kernel_dir, args.dataset, 4).items())
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        if checkpoint.exists():
            state = pickle.loads(checkpoint.read_bytes())
            if state["config"] != config:
                raise ValueError("Checkpoint settings differ")
            print(f"RESUME {state['generated']}", flush=True)
        else:
            rng = random.Random(args.seed)
            seen = {tuple(order) for _, order in bases}
            initial = [(name, order, "", "") for name, order in bases]
            for k in range(24 - len(initial)):
                parent, order = bases[k % len(bases)]
                child, mode = batch.make_child(order, rng, seen, k % 5 == 0)
                initial.append((f"initial{k+1:02d}", child, parent, mode))
            trials = list(pool.map(batch.short_evaluation, [(n, o, 100) for n, o, _, _ in initial]))
            base = trials[0]
            future = pool.submit(second_seed, base)
            a = engine.advance((base, 750, False))
            b = future.result()
            if not np.isfinite(a.score) or not np.isfinite(b.score):
                raise RuntimeError("Baseline failed")
            log = [[t.name, p, m, t.history[100], t.history[100], int(t.name==a.name)]
                   for t, (_, _, p, m) in zip(trials, initial, strict=True)]
            state = dict(config=config, rng=rng, seen=seen, generated=0,
                         population=[a], pending=[t for t in trials[1:] if np.isfinite(t.score)],
                         baseline=a, second_baseline=b, promoted={a.name:a},
                         second={a.name:b}, scores={a.name:1.}, finals={}, log=log)
            promote(pool,state,initial=True)
            batch.publish(state,args.output)
            print(f"INITIALIZED {len(trials)} orders, {len(state['population'])} paired parents",flush=True)

        if state["pending"] and state["generated"] % 32 == 0:
            promote(pool,state)
            batch.publish(state,args.output)
        for size in batch.batches(args.offspring-state["generated"], 8):
            start = perf_counter()
            tasks = []
            rng = state["rng"]
            for j in range(size):
                if j >= 6:
                    parent, order = rng.choice(bases)
                else:
                    candidates = rng.sample(state["population"], min(3,len(state["population"])))
                    best = min(candidates,key=lambda trial:state["scores"][trial.name])
                    parent, order = best.name,best.order
                child, mode = batch.make_child(order,rng,state["seen"],rng.random()<0.2)
                tasks.append((f"child{state['generated']+j+1:04d}",child,parent,mode))
            tested = list(pool.map(batch.short_evaluation,[(n,o,100) for n,o,_,_ in tasks]))
            state["pending"].extend(trial for trial in tested if np.isfinite(trial.score))
            for trial,(_,_,parent,mode) in zip(tested,tasks,strict=True):
                state["log"].append([trial.name,parent,mode,trial.score,trial.score,0])
            state["generated"] += size
            if state["generated"]%32==0 or state["generated"]==args.offspring:
                promote(pool,state)
            batch.publish(state,args.output)
            print(f"BATCH {state['generated']}/{args.offspring} parents={len(state['population'])} "
                  f"elapsed={perf_counter()-start:.2f}s",flush=True)

        if state["pending"]:
            promote(pool,state)
            batch.publish(state,args.output)
        baseline=state["baseline"]
        finalists=select_finalists(state,baseline)
        train=[]
        for trial in [baseline,*finalists]:
            for paired in (trial,state["second"][trial.name]):
                train.append((f"{paired.name}:{paired.seed}","resume",paired))
        batch.record(pool,state,args,train)
        def lp_score(trial):
            return sum(state["finals"][f"{trial.name}:{seed}"]["after_lp"] /
                       state["finals"][f"{baseline.name}:{seed}"]["after_lp"] for seed in SEARCH_SEEDS)
        winner=min([baseline,*finalists],key=lp_score)
        batch.atomic_write(args.output/"selected.json",json.dumps(dict(selected=winner.name,finalists=[t.name for t in finalists])).encode())
        test=[(f"{t.name}:{seed}","new",(t.name,t.order,seed))
              for t in {t.name:t for t in (baseline,winner)}.values() for seed in TEST_SEEDS]
        batch.record(pool,state,args,test)
        batch.atomic_write(args.output/"complete.json",json.dumps(config,indent=2).encode())
        print("COMPLETE",winner.name,flush=True)


if __name__=="__main__":
    main()

"""Evaluate CUDA-generated macro orders on the validated CPU placement engine."""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from learned_order_search import prepare, read_rows, short_evaluation, validate, write_json


def request(process, operation, **data):
    process.stdin.write(json.dumps(dict(operation=operation, **data))+"\n")
    process.stdin.flush()
    response = process.stdout.readline()
    if not response:
        raise RuntimeError(f"CUDA policy stopped with code {process.poll()}")
    return json.loads(response)


def run_search(args, pool, root, method):
    root.mkdir(parents=True,exist_ok=True)
    result = root/"scores.json"
    rows = read_rows(result)
    scores = {tuple(row["order"]):row["score"] for row in rows}
    assert len(rows) == len(scores)
    if len(rows) >= args.budget:
        return rows
    checkpoint = root/f"policy_{len(rows):04d}.pt"
    if not checkpoint.exists() and rows:
        raise RuntimeError(f"Missing policy checkpoint for {len(rows)} archived results")
    if not rows:
        checkpoint = args.output/"shared_warm.pt"
    milestones = sorted({n for n in (256,512,1024,args.budget) if n <= args.budget})
    command = [str(args.torch_python), "-u", str(Path(__file__).with_name("transformer_order_policy.py")),
               "--features", str(args.output/"features.npz"), "--checkpoint", str(checkpoint),
               "--seed", str(args.seed)]
    stalled = 0
    with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as policy:
        print("CUDA_POLICY", method, json.loads(policy.stdout.readline()), flush=True)
        while len(rows) < args.budget:
            start = perf_counter()
            remaining = next(n-len(rows) for n in milestones if n>len(rows))
            size = min(args.batch,remaining)
            sampled = request(policy,"sample",count=size,temperature=args.temperature)["orders"]
            unique = dict.fromkeys(tuple(order) for order in sampled)
            new = [order for order in unique if order not in scores]
            if not new:
                stalled += 1
                if stalled >= 25:
                    raise RuntimeError("The policy sampled only known orders for 25 batches")
                continue
            stalled = 0
            tasks = [(np.asarray(order,dtype=np.int64),args.inner_seed) for order in new]
            outputs = list(pool.map(short_evaluation,tasks))
            for order, output in zip(new,outputs,strict=True):
                rows.append(dict(order=list(order),**output))
                scores[order] = output["score"]
            rewards = []
            for order in sampled:
                score = scores[tuple(order)]
                rewards.append(-score/1e6 if score is not None else -10.0)
            next_checkpoint = root/f"policy_{len(rows):04d}.pt"
            training = method == "reinforce" and len(rewards)>1
            update = request(policy,"commit",train=training,temperature=args.temperature,orders=sampled,
                             rewards=rewards,checkpoint=str(next_checkpoint))
            write_json(result,rows)
            if checkpoint.parent == root and int(checkpoint.stem.split("_")[-1]) not in milestones:
                checkpoint.unlink(missing_ok=True)
            checkpoint = next_checkpoint
            best = min((r["score"] for r in rows if r["score"] is not None),default=None)
            print(method,len(rows),"best",best,"batch_s",round(perf_counter()-start,1),update,flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="adaptec2", choices=("adaptec1","adaptec2"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--torch-python", required=True, type=Path)
    parser.add_argument("--seed", default=913, type=int)
    parser.add_argument("--inner-seed", default=2026, type=int)
    parser.add_argument("--test-seed", default=2034, type=int)
    parser.add_argument("--budget", default=1024, type=int)
    parser.add_argument("--workers", default=12, type=int)
    parser.add_argument("--batch", default=12, type=int)
    parser.add_argument("--temperature", default=0.9, type=float)
    parser.add_argument("--kernel", default=Path("prior-kernels"), type=Path)
    parser.add_argument("--skip-finals",action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    config = {key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()}
    config_path=args.output/"config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("Existing configuration differs")
    write_json(config_path,config)
    bases,(static,adjacency)=prepare(args.dataset,args.kernel)
    features=args.output/"features.npz"
    if not features.exists():
        np.savez(features,static=static,adjacency=adjacency,warm=np.asarray(list(bases.values())))
    results={}
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context("fork")) as pool:
        # Fork CPU workers before creating the CUDA subprocess and its pipes.
        pool.submit(os.getpid).result()
        for method in ("reinforce","frozen"):
            results[method]=run_search(args,pool,args.output/method,method)
        write_json(args.output/"short_complete.json",{k:len(v) for k,v in results.items()})
        if not args.skip_finals:
            for method,rows in results.items():
                for budget in sorted({min(256,args.budget),args.budget}):
                    validate(pool,args.output/f"long_{method}_{budget}",rows[:budget],
                             args.dataset,args.test_seed,args.kernel)


if __name__ == "__main__":
    main()

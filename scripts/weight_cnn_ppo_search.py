"""Paired Bayesian and PPO searches with an optional CNN observation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from scipy.stats import qmc

import learned_order_search as base
import placement_order_ea as engine
from transformer_order_search import request

LANES, HORIZON, WARM, GRID = 8, 4, 32, 64


def layout_image(xy, angles, order, hpwl):
    """Aligned occupancy, area-weighted order rank, and pin-weighted length."""
    extent = engine.grid*engine.step
    pixel = extent/GRID
    sizes = engine.oriented[angles, np.arange(len(order))]
    edges = np.arange(GRID)*pixel
    def coverage(axis):
        lower = np.maximum(xy[:,axis,None],edges)
        upper = np.minimum((xy[:,axis]+sizes[:,axis])[:,None],edges+pixel)
        return np.maximum(0,upper-lower)/pixel

    sx,sy=coverage(0),coverage(1)
    occupancy = sy.T @ sx
    rank = np.empty(len(order))
    rank[order] = np.arange(1,len(order)+1)/len(order)
    weighted = sy.T @ (sx*rank[:,None])
    ordering=np.divide(weighted,occupancy,out=np.zeros_like(weighted),where=occupancy>0)
    _,starts,nets,offsets,net_count,*_=engine.kernel_args
    owner = np.repeat(np.arange(len(order)),np.diff(starts))
    pin = xy[owner] + offsets[angles[owner],np.arange(len(nets))]/2
    low=np.full((net_count,2),np.inf)
    high=np.full((net_count,2),-np.inf)
    np.minimum.at(low,nets,pin)
    np.maximum.at(high,nets,pin)
    span=(high-low).sum(axis=1)
    assert np.isclose(span.sum(),hpwl,rtol=0,atol=1e-6), (span.sum(),hpwl)
    bins=(pin/pixel).astype(int).clip(0,GRID-1)
    load=np.zeros((GRID,GRID))
    np.add.at(load,(bins[:,1],bins[:,0]),span[nets]/np.bincount(nets,minlength=net_count)[nets])
    assert np.isclose(load.sum(),hpwl)
    # Normalization is fixed for the canvas and preserves absolute line cost.
    length = np.log1p(load/(extent/GRID))/8
    assert occupancy.max()<=1+1e-8 and np.isfinite(length).all()
    return np.stack((occupancy.clip(0,1),ordering.clip(0,1),length)).astype(np.float32)


def evaluate(task):
    row,seed,image_path=task
    start=perf_counter()
    order=np.asarray(row["order"],dtype=np.int64)
    trial=engine.initialize("weights",order,seed,100)
    engine.advance((trial,100,False))
    if not np.isfinite(trial.score):
        return dict(row,score=None,before_lp=None,image=None,seconds=perf_counter()-start)
    if image_path is None:
        _,metrics=base.refine(trial.xy*engine.step,trial.angles,trial.score)
        asset=None
    else:
        xy,metrics=base.refine(trial.xy*engine.step,trial.angles,trial.score)
        image=layout_image(xy,trial.angles,order,metrics["after"])
        temp=image_path.with_suffix(".tmp.npz")
        np.savez_compressed(temp,image=image.astype(np.float16),xy=xy,angles=trial.angles)
        temp.replace(image_path)
        asset=str(image_path)
    return dict(row,score=metrics["after"],before_lp=metrics["before"],image=asset,
                lp_seconds=metrics["seconds"],seconds=perf_counter()-start)


def score_batch(pool, rows, seed, directory=None, offset=0):
    tasks=[]
    for i,row in enumerate(rows,offset):
        path=None if directory is None else directory/f"layout_{i:04d}.npz"
        tasks.append((row,seed,path))
    return list(pool.map(evaluate,tasks))


def order_for(weight, features):
    weights = np.tile(weight, 2) if len(weight) == 4 else weight
    return base.weighted_order(weights,*features).tolist()


def best(rows):
    return min((r["score"] for r in rows if r["score"] is not None),default=None)


def initial_samples(args, pool, features):
    root=args.output/"shared"
    root.mkdir(exist_ok=True)
    path=root/"scores.json"
    rows=base.read_rows(path)
    if args.warm_from is not None:
        if rows:
            return rows
        source=args.warm_from
        original=json.loads((source/"config.json").read_text())
        if (original["dataset"], original["seed"], original["inner_seed"], original["test_seed"]) != (
            "adaptec2", args.seed, args.inner_seed, args.test_seed
        ):
            raise ValueError("Archived warm-start settings differ")
        rows=[dict(row,image=None) for row in base.read_rows(source/"shared32.json")]
        assert len(rows)==WARM and all(len(row["weights"])==args.weight_count for row in rows)
        legal=sorted((i for i,row in enumerate(rows) if row["score"] is not None),
                     key=lambda i: rows[i]["score"])[:LANES]
        tasks=[(dict(order=rows[i]["order"],weights=rows[i]["weights"]),
                args.inner_seed,root/f"layout_{i:04d}.npz") for i in legal]
        for i,replayed in zip(legal,pool.map(evaluate,tasks),strict=True):
            assert (replayed["before_lp"],replayed["score"]) == (rows[i]["before_lp"],rows[i]["score"]), i
            rows[i]["image"]=replayed["image"]
        base.write_json(path,rows)
        print("SHARED_REUSED",len(rows),"images",len(legal),"best",best(rows),flush=True)
        return rows
    known={tuple(r["order"]) for r in rows}
    points=qmc.Sobol(args.weight_count,scramble=True,seed=args.seed).random_base2(9)*2-1
    cursor=0
    while len(rows)<WARM:
        block=[]
        while len(block)<LANES:
            weight=points[cursor]
            cursor+=1
            order=order_for(weight,features)
            if tuple(order) in known: continue
            known.add(tuple(order))
            block.append(dict(order=order,weights=weight.tolist()))
        rows.extend(score_batch(pool,block,args.inner_seed,root,len(rows)))
        base.write_json(path,rows)
        print("SHARED",len(rows),best(rows),flush=True)
    return rows


def bayes_search(args, pool, common, features):
    path=args.output/"bayes.json"
    rows=base.read_rows(path) or common.copy()
    assert rows[:WARM]==common
    seen={tuple(row["order"]) for row in rows}
    while len(rows)<args.budget:
        start=perf_counter()
        n=len(rows)
        rng=np.random.default_rng([args.seed,n,413])
        candidates=qmc.Sobol(args.weight_count,scramble=True,seed=rng).random_base2(10)*2-1
        good=[r for r in rows if r["score"] is not None]
        winner=min(good,key=lambda r:r["score"])
        local=np.clip(np.asarray(winner["weights"])+rng.normal(0,.2,(256,args.weight_count)),-1,1)
        candidates=np.vstack((candidates,local))
        priority=base.acquisition(np.array([r["weights"] for r in good]),
                                  np.array([r["score"] for r in good]),candidates)
        used=np.zeros(len(candidates),dtype=bool)
        block=[]
        while len(block)<min(LANES,args.budget-n):
            if used.all(): raise RuntimeError("Bayesian proposal pool exhausted")
            index=np.argmax(np.where(used,-1,priority))
            used[index]=True
            weight=candidates[index]
            order=order_for(weight,features)
            if tuple(order) in seen: continue
            seen.add(tuple(order))
            block.append(dict(weights=weight.tolist(),order=order))
            priority*=1-np.exp(-np.square(candidates-weight).sum(axis=1)/.04)
        rows.extend(score_batch(pool,block,args.inner_seed))
        base.write_json(path,rows)
        print("BAYES",len(rows),best(rows),"batch_s",round(perf_counter()-start,1),flush=True)
    return rows


def observation(row, n, budget, reference, stagnant):
    return dict(scalars=[*row["weights"],row["score"]/reference,row["before_lp"]/reference,
                         1-row["score"]/row["before_lp"],n/budget,min(stagnant,32)/32],
                image=row["image"])


def order_netlist_features(order, edges):
    left, right, strength = edges
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(len(order))
    split = int(0.2 * len(order))
    front_left, front_right = rank[left] < split, rank[right] < split
    spans = np.abs(rank[left] - rank[right]) / max(len(order) - 1, 1)
    return [
        float(strength[front_left & front_right].sum()),
        float(strength[~(front_left | front_right)].sum()),
        float(strength[front_left ^ front_right].sum()),
        float(strength @ spans),
    ]


def quality_reward(score, reference):
    return -1.0 if score is None else (reference - score) / (reference + score)


def ppo_search(args,pool,common,features,image,*,observation_mode="legacy"):
    label = ("cnn_ppo" if image else "scalar_ppo") if observation_mode == "legacy" else observation_mode
    root=args.output/label
    root.mkdir(exist_ok=True)
    path=root/"progress.json"
    if path.exists():
        state=json.loads(path.read_text())
    else:
        legal=sorted((r for r in common if r["score"] is not None),key=lambda r:r["score"])
        if not legal: raise RuntimeError("Shared pool contains no legal layout")
        state=dict(rows=common.copy(),parents=[legal[i%len(legal)] for i in range(LANES)],
                   stagnant=[0]*LANES,updates=0,duplicates=0,proposals=0)
    rows=state["rows"]
    assert rows[:WARM]==common
    if len(rows)>=args.budget: return rows
    seen={tuple(r["order"]) for r in rows}
    legacy = observation_mode == "legacy"
    if legacy:
        reference = best(common)
    else:
        reference = float(np.median([row["score"] for row in common if row["score"] is not None]))
    edges = None
    if observation_mode == "netlist":
        connections = features[1]
        left, right = np.nonzero(np.triu(connections, k=1))
        strength = connections[left, right]
        edges = (left, right, strength / strength.sum())

    def observe(row, stagnant):
        if legacy:
            return observation(row, len(rows), args.budget, reference, stagnant)
        scalars = [*row["weights"], row["score"] / reference]
        if edges is not None:
            scalars.extend(order_netlist_features(row["order"], edges))
        return dict(scalars=scalars)

    checkpoint=root/f"policy_{state['updates']:04d}.pt"
    if state["updates"] and not checkpoint.exists():
        raise RuntimeError(f"Missing {checkpoint}")
    command=[str(args.torch_python),"-u",str(Path(__file__).with_name("weight_cnn_ppo_policy.py")),
             "--seed",str(args.seed),"--checkpoint",str(checkpoint),
             "--weight-count",str(args.weight_count)]
    if image:
        command.append("--image")
    if not legacy:
        command.extend(("--scalar-count", str(args.weight_count + 1 + (4 if edges is not None else 0)),
                        "--device", "cpu"))
    with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as process:
        print("POLICY",label,json.loads(process.stdout.readline()),flush=True)
        stalled=0
        while len(rows)<args.budget:
            start=perf_counter()
            start_n=len(rows)
            rollout=[]
            for _ in range(HORIZON):
                if len(rows)>=args.budget: break
                states = [observe(row, stagnant) for row, stagnant in
                          zip(state["parents"], state["stagnant"], strict=True)]
                reply=request(process,"sample",states=states)
                chosen=[]
                active=[1]*LANES
                for i,(parent,action) in enumerate(zip(state["parents"],reply["actions"],strict=True)):
                    if len(rows)+len(chosen)>=args.budget:
                        active[i]=0
                        continue
                    weights=np.clip(np.asarray(parent["weights"])+.35*np.tanh(action),-1,1)
                    order=order_for(weights,features)
                    state["proposals"]+=1
                    if tuple(order) in seen:
                        state["duplicates"]+=1
                        state["stagnant"][i]+=1
                        continue
                    seen.add(tuple(order))
                    chosen.append(dict(order=order,weights=weights.tolist(),lane=i,parent_score=parent["score"]))
                scores=score_batch(pool,chosen,args.inner_seed,root if legacy else None,len(rows))
                rewards = [0.0 if legacy else -1.0] * LANES
                for child in scores:
                    lane=child["lane"]
                    prev=state["parents"][lane]
                    if not legacy:
                        rewards[lane] = quality_reward(child["score"], reference)
                    if child["score"] is not None and child["score"]<prev["score"]:
                        if legacy:
                            rewards[lane]=100*(prev["score"]-child["score"])/reference
                        state["parents"][lane]=child
                        state["stagnant"][lane]=0
                    else:
                        state["stagnant"][lane]+=1
                    rows.append(dict(child,reward=rewards[lane]))
                rollout.append(dict(states=states,rewards=rewards,active=active,**reply))
            state["updates"]+=1
            next_checkpoint=root/f"policy_{state['updates']:04d}.pt"
            stats=request(process,"update",rollout=rollout,checkpoint=str(next_checkpoint))
            base.write_json(path,state)
            print(label,len(rows),"best",best(rows),"new",len(rows)-start_n,"duplicates",state["duplicates"],
                  "block_s",round(perf_counter()-start,1),stats,flush=True)
            stalled=stalled+1 if start_n==len(rows) else 0
            if stalled>=12:
                raise RuntimeError("The policy generated no new orders for 12 rollouts")
    return rows


def main():
    app=argparse.ArgumentParser(description=__doc__)
    app.add_argument("--output",type=Path,required=True)
    app.add_argument("--torch-python",type=Path,required=True)
    app.add_argument("--seed",type=int,default=951)
    app.add_argument("--inner-seed",type=int,default=2061)
    app.add_argument("--test-seed",type=int,default=2071)
    app.add_argument("--budget",type=int,default=512)
    app.add_argument("--weight-count",type=int,choices=(4,8),default=4)
    app.add_argument("--warm-from",type=Path)
    app.add_argument("--skip-bayes",action="store_true")
    app.add_argument("--kernel",type=Path,default=Path("prior-kernels"))
    args=app.parse_args()
    if args.budget<=WARM:
        app.error("--budget must be greater than the shared warm start")
    args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    if args.warm_from is None:
        config.pop("warm_from")
    if not args.skip_bayes:
        config.pop("skip_bayes")
    config.update(dataset="adaptec2",orientations=4, initializations=100,inner_ea=100,
                  lp="transitive reduction + highs-ipm",menu="four global weights",lanes=LANES,
                  horizon=HORIZON,warm=WARM,image_grid=GRID)
    if args.weight_count == 4:
        config.pop("weight_count")
    else:
        config["menu"]="separate weights for the first 20% and remaining 80%"
    cfg=args.output/"config.json"
    if cfg.exists() and json.loads(cfg.read_text())!=config:
        raise RuntimeError("Existing experiment configuration differs")
    base.write_json(cfg,config)
    _,features=base.prepare("adaptec2",args.kernel,4,True)
    print("CPU_READY",args.seed,engine.grid,engine.step,flush=True)
    with ProcessPoolExecutor(LANES,mp_context=mp.get_context("fork")) as pool:
        pool.submit(os.getpid).result()
        common=initial_samples(args,pool,features)
        methods={}
        for image,label in ((True,"cnn_ppo"),(False,"scalar_ppo")):
            methods[label]=ppo_search(args,pool,common,features,image)
        if not args.skip_bayes:
            methods["bayes"]=bayes_search(args,pool,common,features)
        base.write_json(args.output/"short_complete.json",{label:len(rows) for label,rows in methods.items()})
        for label,rows in methods.items():
            if args.warm_from is not None and args.weight_count == 8 and args.budget == 512:
                # The archived 512-evaluation Bayesian run verified three finalists in each half.
                for split, candidates in (("001_256",rows[:256]),("257_512",rows[256:])):
                    base.validate(pool,args.output/f"long_{label}_{split}",candidates,
                                  "adaptec2",args.test_seed,args.kernel)
            else:
                base.validate(pool,args.output/f"long_{label}",rows,"adaptec2",args.test_seed,args.kernel)


if __name__=="__main__":
    main()

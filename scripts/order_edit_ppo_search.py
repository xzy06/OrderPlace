"""Compare PPO-guided order editing, random editing, and the outer EA."""
import argparse
import copy
import json
import multiprocessing as mp
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

import placement_order_ea as engine
from diverse_placement_order_ea import distance
from learned_order_search import ea_search, prepare, publish_batch, read_rows, short_evaluation, validate, write_json
from transformer_order_search import request

LANES=8
MENU=32
HORIZON=4
WARM=64
PREFIX=64
TOLERANCE=.01


def anchor_orders(bases, source):
    orders=[dict(order=o.tolist(), origin=name) for name,o in bases.items()]
    rank={name:i for i,name in enumerate(engine.names)}
    archive=[]
    for path in sorted(source.glob("seed*/long_bayes/finalists.json")):
        for row in json.loads(path.read_text()):
            if row.get("converged") and row.get("legal"):
                folder, = path.parent.glob(row["name"]+"_*")
                order=[rank[name] for name in json.loads((folder/"order.json").read_text())]
                archive.append((row["score_final"],order,str(folder)))
    best=sorted(archive,key=lambda row:row[0])
    seen={tuple(row["order"]) for row in orders}
    while len(orders)<LANES:
        available=[row for row in best if tuple(row[1]) not in seen]
        if not available:
            raise RuntimeError("Need four distinct converged Bayesian orders")
        if len(orders)==len(bases):
            _,order,origin=available[0]
        else:
            _,order,origin=max(available,key=lambda row:min(distance(row[1],p["order"]) for p in orders))
        orders.append(dict(order=order,origin=origin))
        seen.add(tuple(order))
    return orders


def edit(parent, rng, kind):
    child=parent.copy()
    n=len(parent)
    left=int(rng.integers(n))
    if kind==0:
        low,high=max(0,left-24),min(n-1,left+24)
        right=int(rng.integers(low,high))
        right+=right>=left
        item=child.pop(left)
        child.insert(right,item)
    elif kind==1:
        right=int(rng.integers(n-1))
        right+=right>=left
        child[left],child[right]=child[right],child[left]
    elif kind==2:
        right=int(rng.integers(n-1))
        right+=right>=left
        item=child.pop(left)
        child.insert(right,item)
    else:
        width=int(rng.integers(2,13))
        left=min(left,n-width)
        right=int(rng.integers(n-width+1))
        block=child[left:left+width]
        del child[left:left+width]
        child[right:right]=block
    return child,left,right


def menu(parent, rng, seen, static, conn):
    old=parent["order"]
    top=np.asarray(old[:PREFIX])
    old_features=static[top].mean(axis=0)
    old_connectivity=conn[np.ix_(top,top)].sum()/len(top)
    orders,features,kinds=[],[],[]
    for attempt in range(4096):
        kind=len(orders)%4
        candidate,left,right=edit(old,rng,kind)
        key=tuple(candidate)
        if key in seen:
            continue
        seen.add(key)
        current=np.asarray(candidate[:PREFIX])
        delta=static[current].mean(axis=0)-old_features
        internal=conn[np.ix_(current,current)].sum()/len(current)-old_connectivity
        hot=static[[old[left],old[right]]].reshape(-1)
        emb=[float(kind==k) for k in range(4)]
        n=len(old)
        action=emb+[left/n,right/n,abs(left-right)/n,float(min(left,right)<PREFIX),
                    *hot.tolist(),*delta.tolist(),float(internal)]
        orders.append(candidate)
        features.append(action)
        kinds.append(kind)
        if len(orders)==MENU:
            return orders,features,kinds
    raise RuntimeError("No menu of 32 new candidate orders")


def set_state(row, best_score, reference, static, step):
    prefix=np.asarray(row["order"][:PREFIX])
    return [row["score"]/reference, best_score/reference,
            (row["score"]-best_score)/reference*100,step/HORIZON,*static[prefix].mean(axis=0).tolist()]


def run_blocks(args, pool, root, initial, features, method, target, policy=None):
    path=root/f"{method}.json"
    if path.exists():
        state=json.loads(path.read_text())
    else:
        state=copy.deepcopy(initial)
    static,conn=features
    reference=state["reference"]
    while len(state["rows"])<target:
        t0=perf_counter()
        start=len(state["rows"])
        current=state["elite"].copy()
        seen={tuple(row["order"]) for row in state["rows"]}
        rollout=[]
        for step in range(min(HORIZON,(target-start)//LANES)):
            count=start+step*LANES
            rng=np.random.default_rng([args.seed,count,317])
            reserved=seen.copy()
            menus=[menu(p,rng,reserved,static,conn) for p in current]
            states=[set_state(p,e["score"],reference,static,step)
                    for p,e in zip(current,state["elite"],strict=True)]
            step_data=dict(state=states,menus=[m[1] for m in menus])
            if policy is None:
                choice=rng.integers(0,MENU,LANES).tolist()
            else:
                decision=request(policy,"sample",**step_data)
                choice=decision["action"]
                step_data.update(decision)
            orders=[m[0][i] for m,i in zip(menus,choice,strict=True)]
            result=list(pool.map(short_evaluation,[(np.asarray(o),args.inner_seed) for o in orders]))
            rewards=[]
            for lane,(order,metrics) in enumerate(zip(orders,result,strict=True)):
                parent=current[lane]
                best=state["elite"][lane]
                score=metrics["score"]
                accept=score is not None and score<=best["score"]*(1+TOLERANCE)
                reward=(parent["score"]-score)/reference*100 if accept else 0.
                row=dict(order=order,parent_score=parent["score"],lane=lane,
                         operator=menus[lane][2][choice[lane]],accepted=accept,
                         improved=bool(score is not None and score<parent["score"]),
                         reward=reward,**metrics)
                state["rows"].append(row)
                rewards.append(reward)
                seen.add(tuple(order))
                if accept:
                    current[lane]=row
                    if score<best["score"]:
                        state["elite"][lane]=row
            step_data["reward"]=rewards
            rollout.append(step_data)
        stats={}
        if policy is not None:
            checkpoint=root/f"policy_{len(state['rows']):04d}.pt"
            stats=request(policy,"update",rollout=rollout,checkpoint=str(checkpoint))
            state["policy_checkpoint"]=str(checkpoint)
        write_json(path,state)
        print(method,len(state["rows"]),"best",min(x["score"] for x in state["elite"]),
              "block_s",round(perf_counter()-t0,1),stats,flush=True)
    return state


def run_ppo(args, pool, root, warm, features):
    file=root/"ppo.json"
    old=json.loads(file.read_text()) if file.exists() else {}
    if len(old.get("rows",[]))>=args.budget:
        return old
    start=old.get("policy_checkpoint",str(root/"policy_start.pt"))
    if old and not Path(start).is_file():
        raise RuntimeError(f"Missing policy checkpoint {start}")
    command=[str(args.torch_python),"-u",str(Path(__file__).with_name("order_edit_ppo_policy.py")),
             "--seed",str(args.seed),"--checkpoint",start,"--state-dim","7","--action-dim","18"]
    with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as child:
        print("POLICY",json.loads(child.stdout.readline()),flush=True)
        return run_blocks(args,pool,root,warm,features,"ppo",args.budget,child)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--source",type=Path,default=Path("result/learned_order_adaptec2_20261202"))
    parser.add_argument("--torch-python",type=Path,required=True)
    parser.add_argument("--dataset",default="adaptec2",choices=("adaptec2",))
    parser.add_argument("--seed",type=int,default=941)
    parser.add_argument("--inner-seed",type=int,default=2041)
    parser.add_argument("--test-seed",type=int,default=2051)
    parser.add_argument("--budget",type=int,default=512)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--kernel",type=Path,default=Path("prior-kernels"))
    parser.add_argument("--skip-finals",action="store_true")
    args=parser.parse_args()
    if args.budget<104 or args.budget%LANES:
        parser.error("--budget must be at least 104 and divisible by eight")
    root=args.output
    root.mkdir(parents=True,exist_ok=True)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update(horizon=HORIZON,lanes=LANES,menu=MENU,warm_edits=WARM,tolerance=TOLERANCE,
                  initializations=100,inner_ea=100,lp="highs-ipm with transitive reduction")
    cfg=root/"config.json"
    if cfg.exists() and json.loads(cfg.read_text())!=config:
        raise RuntimeError("Existing configuration does not match")
    write_json(cfg,config)
    bases,features=prepare(args.dataset,args.kernel)
    print("CPU_READY",args.seed,flush=True)
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context("fork")) as pool:
        pool.submit(os.getpid).result()
        path=root/"anchors.json"
        anchors=read_rows(path)
        if not anchors:
            publish_batch(pool,anchor_orders(bases,args.source),anchors,path,args.inner_seed,"anchors")
        legal=[row for row in anchors if row["score"] is not None]
        best=min(legal,key=lambda r:r["score"])
        elite=[row if row["score"] is not None else best for row in anchors]
        initial=dict(rows=anchors,elite=elite,reference=best["score"])
        warm=run_blocks(args,pool,root,initial,features,"warm",LANES+WARM)
        ppo=run_ppo(args,pool,root,warm,features)["rows"]
        random_rows=run_blocks(args,pool,root,warm,features,"random",args.budget)["rows"]
        ea_file=root/"ea.json"
        ea=read_rows(ea_file) or anchors.copy()
        ea_search(pool,ea_file,ea,args.budget,args.inner_seed,args.seed,bases,LANES)
        methods=dict(ppo=ppo,random=random_rows,ea=ea)
        write_json(root/"short_complete.json",{name:len(rows) for name,rows in methods.items()})
        if not args.skip_finals:
            for method,rows in methods.items():
                validate(pool,root/f"long_{method}",rows,args.dataset,args.test_seed,args.kernel)


if __name__=="__main__":
    main()

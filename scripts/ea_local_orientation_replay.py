"""Test local four-orientation replay as a second mutation in the (1+1)-EA."""
import argparse
import ast
import csv
import json
from itertools import count
from pathlib import Path
import random
from statistics import mean
from textwrap import dedent
from time import perf_counter

import numpy as np
from numba import njit

from benchmark_orientation_order import load_kernels
from local_orientation_replay import Instance, get_placedb
from order_generator import create_context_from_placedb, get_order_generator
from utils import _compute_macro_features


def load_replay_decoder(sources):
    functions = {}
    for path in sources:
        for node in ast.parse(path.read_text(encoding="utf-8-sig")).body:
            if isinstance(node, ast.FunctionDef) and node.name in ("place", "decode"):
                functions[node.name] = node
    place, decode = (functions[n] for n in ("place", "decode"))
    for node in (place, decode):
        node.decorator_list = [ast.Name(id="njit", ctx=ast.Load())]
    decode.args.args += [ast.arg(arg="parent_xy"), ast.arg(arg="fixed_angles")]
    for line in decode.body:
        if isinstance(line, ast.Assign) and isinstance(line.targets[0], ast.Name) and line.targets[0].id == "angles":
            line.value = ast.parse("np.zeros(len(guide), dtype=np.int64)", mode="eval").body
    loop = next(i for i, line in enumerate(decode.body) if isinstance(line, ast.For))
    decode.body[loop:loop] = ast.parse(dedent("""
        for fixed in range(len(fixed_angles)):
            angle = fixed_angles[fixed]
            if angle >= 0:
                x, y = parent_xy[fixed]
                angles[fixed] = angle
                place(fixed, x, y, occupied, placed, low, high,
                      footprints[angle], starts, nets, offsets[angle], step)
    """)).body
    namespace = {"np": np, "njit": njit}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[place,decode],type_ignores=[])),
                 "local_replay_kernel", "exec"), namespace)
    return namespace["decode"]


def field_order(names):
    db=get_placedb("adaptec1")
    _compute_macro_features(db)
    context=create_context_from_placedb(db,160,72)
    rule=get_order_generator("field_potential")
    indices={name:i for i,name in enumerate(names)}
    order=[]
    while context.remaining_macros:
        chosen=rule.select_next(context)
        context.remaining_macros.remove(chosen)
        context.placed_macros[chosen]={}
        order.append(indices[chosen])
    return np.array(order,dtype=np.int64)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=2026)
    parser.add_argument("--replay-every",type=int,choices=(0,2,10),required=True)
    parser.add_argument("--ea",type=int,default=2000)
    parser.add_argument("--replay-start",type=int,default=0)
    parser.add_argument("--long",action="store_true")
    parser.add_argument("--order-mode",choices=("baseline","global_swap","local_field"),default="baseline")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    paths=[args.source_dir/"compiled_replay.py",args.source_dir/"compare_orientations.py"]
    baseline_decode,_,_=load_kernels(paths)
    replay_decode=load_replay_decoder(paths)
    inst=Instance()
    grid,step=160,72
    order=field_order(inst.names)
    n=len(inst.names)
    pins=np.concatenate(inst.groups)
    starts=np.cumsum([0]+[len(p) for p in inst.groups],dtype=np.int64)
    footprints=(inst.sizes+step-1)//step
    kernel=(footprints,starts,inst.nets[pins],np.ascontiguousarray(inst.offsets[:,pins,:]),inst.net_count,grid,step,4)
    rng=random.Random(args.seed)
    replay_rng=np.random.default_rng(args.seed+100)
    empty_xy=np.empty((0,2),dtype=np.int64)
    empty_angles=np.empty(0,dtype=np.int64)
    guides=[np.array([(rng.randrange(grid),rng.randrange(grid)) for _ in order]) for _ in range(100)]
    xy,a,score=baseline_decode(order,guides[0],*kernel,0)
    tx,ta,ts=replay_decode(order,guides[0],*kernel,empty_xy,empty_angles)
    assert score==ts and np.array_equal(xy,tx) and np.array_equal(a,ta)
    tx,ta,ts=replay_decode(order[:0],xy,*kernel,xy,a)
    assert score==ts and np.array_equal(xy,tx) and np.array_equal(a,ta)
    best=np.inf
    best_trace=[]
    checks=[]
    stats={op:dict(evaluations=0,accepted=0,legal=0,seconds=0.0) for op in ("init","swap","replay","order_swap")}
    strategy=f"field_replay_every_{args.replay_every}"
    def save(label,xy,a):
        with (args.output/label).open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(["macro","x","y","orientation_degrees"])
            w.writerows((name,*coords*step,90*angle) for name,coords,angle in zip(inst.names,xy,a))
    with (args.output/"trace.csv").open("w",newline="") as f:
        rows=csv.writer(f)
        rows.writerow(["stage","evaluation","candidate_hpwl","best_hpwl","accepted","seconds","group_size"])
        for k in count() if args.long else range(100+args.ea):
            replay_group=None
            candidate_order=order
            start=perf_counter()
            if k<100:
                op="init"
                candidate_guide=guides[k]
                xy,angles,score=replay_decode(order,candidate_guide,*kernel,empty_xy,empty_angles)
            else:
                evaluation=k-99
                if evaluation==1:
                    assert np.isfinite(best)
                    initial=best
                    best_trace.append(best)
                    print("initial_best",best,flush=True)
                a,b=rng.sample(range(n),2)
                if args.replay_every and evaluation>args.replay_start and (evaluation-args.replay_start)%args.replay_every==0:
                    op="replay"
                    local=stats[op]["evaluations"]
                    group_size=(4,8,12)[local%3]
                    replay_group=inst.select_group(best_xy*step,best_angles,replay_rng,group_size,local)
                    group_order=np.array(sorted(replay_group,key=lambda i:-inst.sizes[0,i].prod())
                                         if local%3==0 else replay_rng.permutation(replay_group))
                    if args.order_mode=="local_field":
                        group_order=order[np.isin(order,replay_group)]
                    fixed_angles=best_angles.copy()
                    fixed_angles[replay_group]=-1
                    xy,angles,score=replay_decode(group_order,best_xy,*kernel,best_xy,fixed_angles)
                elif args.order_mode=="global_swap" and evaluation>args.replay_start:
                    op="order_swap"
                    candidate_guide=best_guide
                    candidate_order=order.copy()
                    candidate_order[[a,b]]=candidate_order[[b,a]]
                    xy,angles,score=replay_decode(candidate_order,candidate_guide,*kernel,empty_xy,empty_angles)
                else:
                    op="swap"
                    candidate_guide=best_guide.copy()
                    candidate_guide[[a,b]]=candidate_guide[[b,a]]
                    xy,angles,score=replay_decode(order,candidate_guide,*kernel,empty_xy,empty_angles)
            elapsed=perf_counter()-start
            record=stats[op]
            record["evaluations"]+=1
            record["seconds"]+=elapsed
            record["legal"]+=int(np.isfinite(score))
            accepted=score<best
            if accepted:
                record["accepted"]+=1
                if replay_group is not None:
                    fixed=fixed_angles>=0
                    assert np.array_equal(xy[fixed],best_xy[fixed]) and np.array_equal(angles[fixed],best_angles[fixed])
                    candidate_guide=best_guide.copy()
                    candidate_guide[replay_group]=xy[replay_group]
                best,best_xy,best_angles,best_guide=score,xy,angles,candidate_guide
                order=candidate_order
            rows.writerow([op,k+1,score,best,accepted,elapsed,len(replay_group) if replay_group else 0])
            if k>=100:
                best_trace.append(best)
                if evaluation%500==0:
                    f.flush()
                    print("EA",evaluation,"best",best,"replay accepted",stats["replay"]["accepted"],flush=True)
                if args.long and evaluation>=10000 and evaluation%5000==0:
                    old=best_trace[evaluation-5000]
                    gain=(old-best)/old
                    checks.append(dict(evaluations=evaluation,gain=gain,best_hpwl=best))
                    print("window improvement",gain,flush=True)
                    if gain<0.005:
                        break
    inst.check(best_xy*step,best_angles)
    assert inst.score(best_xy*step,best_angles)==best
    save(f"{strategy}_4orientations.csv",best_xy,best_angles)
    summary=dict(grid=grid,step=step,seed=args.seed,initializations=100,replay_every=args.replay_every,replay_start=args.replay_start,order_mode=args.order_mode,operators=stats,
        runs=[dict(strategy=strategy,orientations=4,initialization_best=initial,final_hpwl=best,
        evaluations=evaluation,plateau_checks=checks)])
    (args.output/"macro_order.json").write_text(json.dumps([inst.names[i] for i in order],indent=2)+"\n")
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()

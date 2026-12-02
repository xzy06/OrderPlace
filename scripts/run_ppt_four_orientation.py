"""Run the report's four-orientation WireMask-BBO protocol on an ISPD circuit."""
import argparse
import csv
import json
from itertools import count
from pathlib import Path
import random
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from benchmark_orientation_order import grid_setting, get_placedb, load_kernels, _compute_macro_features


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("adaptec1","adaptec2"),default="adaptec2")
    p.add_argument("--init-seed",type=int,required=True)
    p.add_argument("--ea-seed",type=int,required=True)
    p.add_argument("--source-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--ea-limit",type=int,help="Fixed EA budget, otherwise use the plateau condition")
    p.add_argument("--orientations",type=int,choices=(1,4),default=4)
    p.add_argument("--order-rule",choices=("wiremask_ppt","adaptive_cluster_entropy"),default="wiremask_ppt")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    started=perf_counter()
    db=get_placedb(args.dataset)
    _compute_macro_features(db)
    names=sorted(db.node_info,key=lambda n:db.node_info[n]["area_sum"],reverse=True)
    macro_ids={name:i for i,name in enumerate(names)}
    grid,step=grid_setting[args.dataset].values()
    if args.order_rule=="adaptive_cluster_entropy":
        from adaptec2_orderplace_rule import adaptive_cluster_entropy_order
        names=adaptive_cluster_entropy_order(db,grid,step)
        macro_ids={name:i for i,name in enumerate(names)}
    sizes=np.array([[db.node_info[n]["x"],db.node_info[n]["y"]] for n in names],dtype=np.int64)
    per_macro=[[] for _ in names]
    for net,entry in enumerate(db.net_info.values()):
        for name,pin in entry["nodes"].items():
            i=macro_ids[name]
            offset=sizes[i]/2+[pin["x_offset"],pin["y_offset"]]
            per_macro[i].append((net,*offset))
    starts=np.cumsum([0]+[len(pins) for pins in per_macro],dtype=np.int64)
    pins=[pin for group in per_macro for pin in group]
    nets=np.array([pin[0] for pin in pins],dtype=np.int64)
    doubled=2*np.array([pin[1:] for pin in pins])
    assert np.array_equal(doubled,np.rint(doubled))
    decoder=SimpleNamespace(sizes=sizes,step=step,grid=grid,pins=per_macro,
        net_count=len(db.net_info),data=(None,starts,nets,doubled.astype(np.int64)))
    decode,geometry,check_layout=load_kernels([
        args.source_dir/"compiled_replay.py",args.source_dir/"compare_orientations.py"])
    oriented,footprints,rotated_offsets=geometry(decoder)
    kernel_args=(footprints,starts,nets,rotated_offsets,decoder.net_count,grid,step,args.orientations,0)
    order=np.arange(len(names),dtype=np.int64)
    init_rng=random.Random(str(args.init_seed))
    ea_rng=random.Random(str(args.ea_seed))
    init_count=20
    guides=[np.array([divmod(init_rng.randrange(grid**2),grid) for _ in order]) for _ in range(init_count)]
    prepare_seconds=perf_counter()-started
    tick=perf_counter()
    decode(order,guides[0],*kernel_args)
    jit_seconds=perf_counter()-tick
    best=np.inf
    best_history=[]
    checks=[]
    init_legal,ea_legal,ea_accepted=0,0,0
    init_seconds,ea_seconds=0.,0.
    with (args.output/"trace.csv").open("w",newline="") as f:
        rows=csv.writer(f)
        rows.writerow(["phase","attempt","mhpwl","best_mhpwl","accepted","macro_a","macro_b","seconds"])
        for k in count() if args.ea_limit is None else range(init_count+args.ea_limit):
            pair=[]
            if k<init_count:
                attempt=k+1
                stage="init"
                guide=guides[k]
            else:
                attempt=k-init_count+1
                stage="ea"
                pair=ea_rng.sample(range(len(order)),2)
                guide=best_guide.copy()
                guide[pair]=guide[pair[::-1]]
            t=perf_counter()
            xy,angles,hpwl=decode(order,guide,*kernel_args)
            elapsed=perf_counter()-t
            legal=np.isfinite(hpwl)
            improved=hpwl<best
            if improved:
                best,best_xy,best_angles,best_guide=hpwl,xy,angles,guide
            rows.writerow([stage,attempt,hpwl if legal else "",best,int(improved),
                *(names[i] for i in pair),*(["",""] if not pair else []),elapsed])
            if stage=="init":
                init_legal+=int(legal)
                init_seconds+=elapsed
                if attempt==init_count:
                    assert np.isfinite(best), "No legal initial layout"
                    initial=best
                    best_history.append(best)
                    f.flush()
                    print(f"Best after {init_count} initializations: {initial:g} ({init_legal}/{init_count} legal)",flush=True)
            else:
                ea_legal+=int(legal)
                ea_accepted+=int(improved)
                ea_seconds+=elapsed
                best_history.append(best)
                if attempt%1000==0:
                    f.flush()
                    print(f"EA {attempt}: best {best:g}, accepted {ea_accepted}",flush=True)
                if attempt>=10000 and attempt%5000==0:
                    old=best_history[attempt-5000]
                    gain=(old-best)/old
                    checks.append(dict(evaluations=attempt,best_hpwl=best,gain=gain))
                    print(f"Last 5000 reduction: {gain:.4%}",flush=True)
                    if gain<0.005 and args.ea_limit is None:
                        break
    check_layout(decoder,best_xy,best_angles,oriented,best)
    with (args.output/f"{args.order_rule}_{args.orientations}orientations.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["macro","x","y","orientation_degrees"])
        w.writerows((name,*(p*step),90*a) for name,p,a in zip(names,best_xy,best_angles))
    result=dict(strategy=args.order_rule,orientations=args.orientations,initialization_best=initial,final_hpwl=best,
        evaluations=attempt,init_legal=init_legal,ea_legal=ea_legal,ea_accepted=ea_accepted,plateau_checks=checks)
    s=dict(dataset=args.dataset,grid=grid,step=step,macros=len(names),macro_nets=decoder.net_count,
        init_seed=args.init_seed,ea_seed=args.ea_seed,initializations=init_count,prepare_seconds=prepare_seconds,
        jit_seconds=jit_seconds,init_seconds=init_seconds,ea_seconds=ea_seconds,total_seconds=perf_counter()-started,runs=[result])
    (args.output/"summary.json").write_text(json.dumps(s,indent=2)+"\n")
    print(json.dumps(s),flush=True)


if __name__=="__main__":
    main()

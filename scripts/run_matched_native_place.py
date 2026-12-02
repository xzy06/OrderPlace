"""Run EGPlace or C2FPlace at the shared adaptec2 grid and evaluation budget."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np

GRID=158
STEP=96
EXTENT=GRID*STEP
INIT=20
BUDGET=5000


def save_layout(out,names,rows):
    with out.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["macro","x","y","orientation_degrees"])
        w.writerows((name,int(x),int(y),int(a)*90) for name,(x,y,a) in zip(names,rows,strict=True))


def egplace(args):
    from canvas import Canvas,rotate_offset
    from place_modules import greedy_place
    from placedb import ClusterDB,PlaceDB
    from population import Population,Solution

    db=ClusterDB(PlaceDB("adaptec2"))
    db.width=db.height=EXTENT
    assert not db.port_info
    order=list(db.id_to_cluster)
    names=[db.cluster_info[i]["nodes"][0] for i in order]
    assert len(names)==566 and len(db.net_info)==4201
    index={idx:i for i,idx in enumerate(order)}
    shape=np.asarray([(db.cluster_info[c]["x"],db.cluster_info[c]["y"]) for c in order])
    dims=np.stack([shape,shape[:,::-1]]*2)
    footprints=np.ceil(dims/STEP).astype(int)
    starts,owners,offsets=[],[],[]
    for net in db.net_info.values():
        starts.append(len(owners))
        for pin_id in sorted(net["pins"]):
            pin=db.pin_info[pin_id]
            i=index[pin["cluster"]]
            owners.append(i)
            offsets.append([dims[a,i]/2+rotate_offset(pin["x"],pin["y"],a) for a in range(4)])
    starts,owners,offsets=map(np.asarray,(starts,owners,offsets))
    def extract(sol):
        rows=np.array([(sol.position[c]["x"],sol.position[c]["y"],sol.position[c].get("angle",0)) for c in order])
        p,a=rows[:,:2],rows[:,2]
        legal=not sol.overlap.any() and (p>=0).all() and (p+footprints[a,np.arange(len(rows))]<=GRID).all()
        pins=STEP*p[owners]+offsets[np.arange(len(owners)),a[owners]]
        score=float((np.maximum.reduceat(pins,starts,axis=0)-np.minimum.reduceat(pins,starts,axis=0)).sum())
        return rows,legal,score
    random.seed(args.init_seed)
    np.random.seed(args.init_seed)
    population=Population(5,w_r=0,w_o=0)
    best=np.inf
    best_rows=None
    valid_init=valid_ea=0
    ea_seconds=0.
    with (args.output/"trace.csv").open("w",buffering=1,newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["phase","attempt","candidate_hpwl","best_hpwl","legal","seconds"])
        for i in range(1,INIT+args.ea+1):
            if i==INIT+1:
                assert population.solutions
                initial=best
                init_layout=best_rows
                random.seed(args.ea_seed)
                np.random.seed(args.ea_seed)
                print(f"Best initial HPWL {initial:g}; {valid_init}/{INIT} legal",flush=True)
            tick=perf_counter()
            if i<=INIT:
                candidate=Solution(greedy_place(Canvas(db,grid=GRID,track_rudy=False,
                                 four_orientations=args.orientations==4),order))
            else:
                parent=population.select()
                candidate=parent.adjust_position(db,parent.select_module(db))
            rows,legal,score=extract(candidate)
            # Keep the native population policy. Report the best legal layout
            # separately, using physical pin positions for evaluation.
            population.add(candidate)
            if legal and score<best:
                best,best_rows=score,rows
            took=perf_counter()-tick
            if i<=INIT:
                valid_init+=int(legal)
            else:
                valid_ea+=int(legal)
                ea_seconds+=took
                if (i-INIT)%500==0:
                    print(f"EA {i-INIT}: best legal HPWL {best:g}; mean {ea_seconds/(i-INIT):.4f}s",flush=True)
            writer.writerow(["init" if i<=INIT else "ea",i if i<=INIT else i-INIT,
                             score,best,int(legal),took])
    assert best_rows is not None
    if init_layout is not None:
        save_layout(args.output/"initial_layout.csv",names,np.column_stack((init_layout[:,:2]*STEP,init_layout[:,2])))
    rows=np.column_stack((best_rows[:,:2]*STEP,best_rows[:,2]))
    return names,rows,dict(initialization_best=float(initial) if np.isfinite(initial) else None,
        final_hpwl=best,init_legal=valid_init,ea_legal=valid_ea,ea_seconds=ea_seconds)


def c2fplace(args):
    from c2fplace_ea import C2FPlaceEA
    from c2fplace_four_orientation import FourOrientationC2FPlace
    from place_db import PlaceDB

    db=PlaceDB("adaptec2")
    db.chip_width=db.chip_height=EXTENT
    db.global_grid_size=GRID
    # Retain the public coarse-search algorithm and phase-specific removal
    # proportions. All branches use the shared grid without fine-grid tuning.
    initializer={}
    class SeededEvolution:
        def _evolve_population(self,population,best_ever,best_hpwl_individual,*rest):
            initializer["best"]=best_hpwl_individual.hpwl
            initializer["valid"]=len(population)
            initializer["phenotype"]=best_hpwl_individual.phenotype.copy()
            random.seed(args.ea_seed)
            np.random.seed(args.ea_seed)
            tick=perf_counter()
            result=super()._evolve_population(population,best_ever,best_hpwl_individual,*rest)
            initializer["seconds"]=perf_counter()-tick
            return result
    base=FourOrientationC2FPlace if args.orientations==4 else C2FPlaceEA
    class Runner(SeededEvolution,base):
        pass
    early=args.ea//2
    solver=Runner(db,pop_size=INIT,coarse_grid_size=GRID,coarse_only=True,hpwl_only=True,
        lambda_cong=0,stage1_iters=early,stage2_iters=args.ea-early,stage3_iters=0,
        ripup_ratio_strategy="random_stage",seed=args.init_seed)
    assert solver.num_nodes==566 and len(solver.net_weights)==4201
    assert solver.global_cell_width==solver.global_cell_height==STEP
    def rows(phenotype):
        pos=np.asarray(phenotype)
        if args.orientations==1:
            pos=np.column_stack((pos,np.zeros(len(pos),dtype=int)))
        return np.column_stack((pos[:,:2]*STEP,pos[:,2]))
    count=0
    mutate=solver._mutate
    def timed_mutate(genotype):
        nonlocal count
        candidate=mutate(genotype)
        count+=1
        if count%500==0:
            print(f"EA {count}: latest scoring HPWL {candidate[2]:g}",flush=True)
        return candidate
    solver._mutate=timed_mutate
    save=str(args.output/"native_best.pl")
    best=solver.run(verbose=True,save_path=save)
    assert count==args.ea
    assert solver.validate_individual(best).is_valid
    names=solver.node_id_to_name
    save_layout(args.output/"initial_layout.csv",names,rows(initializer["phenotype"]))
    return names,rows(best.phenotype),dict(initialization_best=initializer["best"],final_hpwl=best.hpwl,
        init_legal=initializer["valid"],ea_seconds=initializer["seconds"],native_trace=solver._hpwl_log_path(save))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method",choices=("egplace","c2fplace"),required=True)
    p.add_argument("--orientations",choices=(1,4),type=int,required=True)
    p.add_argument("--init-seed",type=int,required=True)
    p.add_argument("--ea-seed",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--ea",type=int,default=BUDGET)
    args=p.parse_args()
    args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=False)
    source=args.source.resolve()
    sys.path.insert(0,str(source))
    os.chdir(source)
    tick=perf_counter()
    names,rows,result=(egplace if args.method=="egplace" else c2fplace)(args)
    assert np.isfinite(result["final_hpwl"])
    save_layout(args.output/f"{args.method}_{args.orientations}orientations.csv",names,rows)
    result.update(strategy=args.method,orientations=args.orientations,evaluations=args.ea)
    summary=dict(dataset="adaptec2",grid=GRID,step=STEP,macros=len(names),macro_nets=4201,
        initializations=INIT,init_seed=args.init_seed,ea_seed=args.ea_seed,congestion=False,
        total_seconds=perf_counter()-tick,runs=[result])
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()

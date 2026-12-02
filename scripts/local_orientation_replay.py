"""Try connected groups of macros on the continuous post-LP adaptec1 layout."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from benchmark_orientation_order import get_placedb


@njit
def choose_location(obstacles, obstacle_sizes, ref, size, low, high, pin_nets, offsets, extent):
    """Minimize incremental HPWL over integer positions for one orientation."""
    limit_x, limit_y = extent-size[0], extent-size[1]
    xs = np.empty(3+2*len(obstacles)+4*len(pin_nets), dtype=np.int64)
    ys = np.empty_like(xs)
    xs[:3] = (0, limit_x, min(limit_x,ref[0]))
    ys[:3] = (0, limit_y, min(limit_y,ref[1]))
    n = 3
    for k in range(len(obstacles)):
        px,py=obstacles[k]
        w,h=obstacle_sizes[k]
        xs[n],xs[n+1]=max(0, min(limit_x,px-size[0])),max(0,min(limit_x,px+w))
        ys[n],ys[n+1]=max(0, min(limit_y,py-size[1])),max(0,min(limit_y,py+h))
        n += 2
    for k in range(len(pin_nets)):
        net=pin_nets[k]
        if low[net,0] > high[net,0]:
            continue
        for bounds in (low,high):
            px,py=bounds[net]-offsets[k]
            xs[n],xs[n+1]=max(0,min(limit_x,px//2)),max(0,min(limit_x,(px+1)//2))
            ys[n],ys[n+1]=max(0,min(limit_y,py//2)),max(0,min(limit_y,(py+1)//2))
            n += 2
    xs,ys=np.unique(xs[:n]),np.unique(ys[:n])
    blocked = np.zeros((len(xs)+1,len(ys)+1),dtype=np.int32)
    for k in range(len(obstacles)):
        px,py=obstacles[k]
        w,h=obstacle_sizes[k]
        x0 = np.searchsorted(xs,px-size[0],side="right")
        x1 = np.searchsorted(xs,px+w)
        y0 = np.searchsorted(ys,py-size[1],side="right")
        y1 = np.searchsorted(ys,py+h)
        blocked[x0,y0]+=1
        blocked[x1,y0]-=1
        blocked[x0,y1]-=1
        blocked[x1,y1]+=1
    cost_x=np.zeros(len(xs),dtype=np.int64)
    cost_y=np.zeros(len(ys),dtype=np.int64)
    for k in range(len(pin_nets)):
        net=pin_nets[k]
        if low[net,0] > high[net,0]:
            continue
        for i in range(len(xs)):
            value=2*xs[i]+offsets[k,0]
            cost_x[i]+=max(low[net,0]-value,value-high[net,0],0)
        for j in range(len(ys)):
            value=2*ys[j]+offsets[k,1]
            cost_y[j]+=max(low[net,1]-value,value-high[net,1],0)
    best_cost,best_distance,bx,by=10**15,10**15,-1,-1
    for i in range(len(xs)):
        row=0
        for j in range(len(ys)):
            row+=blocked[i,j]
            blocked[i,j]=row
            if i>0:
                blocked[i,j]+=blocked[i-1,j]
            if blocked[i,j]:
                continue
            cost=cost_x[i]+cost_y[j]
            if cost>best_cost:
                continue
            distance=(xs[i]-ref[0])**2+(ys[j]-ref[1])**2
            if (cost,distance)<(best_cost,best_distance):
                best_cost,best_distance,bx,by=cost,distance,xs[i],ys[j]
    return best_cost,best_distance,bx,by


class Instance:
    def __init__(self):
        db=get_placedb("adaptec1")
        self.names=list(db.node_info)
        self.extent=11520
        macro_index={name:i for i,name in enumerate(self.names)}
        sizes=np.array([[db.node_info[n][axis] for axis in ("x","y")] for n in self.names],dtype=np.int64)
        self.sizes=np.stack([sizes[:,::-1] if a%2 else sizes for a in range(4)])
        owners,nets,offsets=[],[],[]
        for net,entry in enumerate(db.net_info.values()):
            for name,pin in entry["nodes"].items():
                i=macro_index[name]
                x,y=pin["x_offset"],pin["y_offset"]
                rotated=np.array([[x,y],[-y,x],[-x,-y],[y,-x]])
                pin_offsets=self.sizes[:,i]+2*rotated
                assert np.array_equal(pin_offsets,np.rint(pin_offsets))
                owners.append(i)
                nets.append(net)
                offsets.append(pin_offsets)
        self.owners,self.nets=np.array(owners),np.array(nets)
        self.offsets=np.array(offsets,dtype=np.int64).transpose(1,0,2).copy()
        self.net_count=len(db.net_info)
        self.groups=[np.flatnonzero(self.owners==i) for i in range(len(self.names))]
        incidence=np.zeros((len(self.names),self.net_count))
        incidence[self.owners,self.nets]=1
        self.connections=(incidence / np.maximum(1,incidence.sum(axis=0))) @ incidence.T
        np.fill_diagonal(self.connections,0)
        self.degrees=incidence.sum(axis=1)

    def read_layout(self,path):
        by_name={}
        if path.suffix==".pl":
            for line in path.read_text().splitlines():
                fields=line.split()
                if len(fields)==5 and fields[3]==":":
                    by_name[fields[0]]=(float(fields[1]),float(fields[2]),("N","W","S","E").index(fields[4]))
        else:
            with path.open() as f:
                for row in csv.DictReader(f):
                    by_name[row["macro"]]=(float(row["x"]),float(row["y"]),int(row["orientation_degrees"])//90)
        assert set(by_name)==set(self.names)
        data=np.array([by_name[n] for n in self.names])
        assert np.array_equal(data,np.rint(data))
        return data[:,:2].astype(np.int64),data[:,2].astype(np.int64)

    def bounds(self,xy,angles,include):
        pins=include[self.owners]
        owners,nets=self.owners[pins],self.nets[pins]
        locations=2*xy[owners]+self.offsets[angles[owners],pins]
        low=np.full((self.net_count,2),10**9,dtype=np.int64)
        high=np.full_like(low,-10**9)
        np.minimum.at(low,nets,locations)
        np.maximum.at(high,nets,locations)
        return low,high

    def score(self,xy,angles):
        low,high=self.bounds(xy,angles,np.ones(len(xy),dtype=bool))
        return (high-low).sum()/2

    def check(self,xy,angles):
        sizes=self.sizes[angles,np.arange(len(xy))]
        assert (xy>=0).all() and (xy+sizes<=self.extent).all()
        i,j=np.tril_indices(len(xy),-1)
        assert not ((xy[i]<xy[j]+sizes[j]) & (xy[j]<xy[i]+sizes[i])).all(axis=1).any()

    def select_group(self,xy,angles,rng,count,attempt):
        low,high=self.bounds(xy,angles,np.ones(len(xy),dtype=bool))
        net_score=(high-low).sum(axis=1)
        weights=np.bincount(self.owners,weights=net_score[self.nets],minlength=len(xy))
        seed=int(rng.choice(len(xy),p=weights/weights.sum()))
        group=[seed]
        center=xy+self.sizes[angles,np.arange(len(xy))]/2
        while len(group)<count:
            weight=self.connections[group].sum(axis=0)
            if attempt%2:
                distance=np.abs(center-center[seed]).sum(axis=1)
                weight += 0.15*np.exp(-distance/1300)
            weight[group]=0
            if weight.sum()==0:
                weight[:]=1
                weight[group]=0
            group.append(int(rng.choice(len(xy),p=weight/weight.sum())))
        return group

    def rebuild(self,xy,angles,group,rng,attempt):
        trial=xy.copy()
        facing=angles.copy()
        include=np.ones(len(xy),dtype=bool)
        include[group]=False
        low,high=self.bounds(trial,facing,include)
        order=sorted(group,key=lambda i:-self.sizes[0,i].prod()) if attempt%3==0 else rng.permutation(group)
        for i in order:
            group_pins=self.groups[i]
            net_ids=self.nets[group_pins]
            obstacles=trial[include]
            obstacle_sizes=self.sizes[facing[include],np.flatnonzero(include)]
            # Prefer the old orientation on exact ties.
            candidates=[(int(facing[i])+shift)%4 for shift in range(4)]
            best=None
            for a in candidates:
                cost,distance,x,y=choose_location(obstacles,obstacle_sizes,xy[i],self.sizes[a,i],
                    low,high,net_ids,self.offsets[a,group_pins],self.extent)
                if x>=0 and (best is None or (cost,distance)<best[:2]):
                    best=cost,distance,x,y,a
            if best is None:
                return None
            _,_,x,y,a=best
            trial[i]=(x,y)
            facing[i]=a
            include[i]=True
            pins=2*trial[i]+self.offsets[a,group_pins]
            np.minimum.at(low,net_ids,pins)
            np.maximum.at(high,net_ids,pins)
        return trial,facing,(high-low).sum()/2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layout",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--expected",type=int,required=True)
    p.add_argument("--attempts",type=int,default=240)
    p.add_argument("--seed",type=int,default=2026)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    inst=Instance()
    xy,angles=inst.read_layout(args.layout)
    inst.check(xy,angles)
    original_xy, original_angles=xy.copy(),angles.copy()
    initial=best=inst.score(xy,angles)
    assert initial==args.expected,(initial,args.expected)
    rng=np.random.default_rng(args.seed)
    accepted=failed=0
    start=perf_counter()
    with (args.output/"trace.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["attempt","group_size","candidate_hpwl","best_hpwl","accepted","group_macros"])
        for attempt in range(args.attempts):
            count=(4,8,12)[attempt%3]
            group=inst.select_group(xy,angles,rng,count,attempt)
            candidate=inst.rebuild(xy,angles,group,rng,attempt)
            improved=False
            if candidate is None:
                failed+=1
                score=None
            else:
                new_xy,new_angles,score=candidate
                if score<best:
                    mask=np.ones(len(xy),dtype=bool)
                    mask[group]=False
                    assert np.array_equal(xy[mask],new_xy[mask]) and np.array_equal(angles[mask],new_angles[mask])
                    inst.check(new_xy,new_angles)
                    assert inst.score(new_xy,new_angles)==score
                    xy,angles,best=new_xy,new_angles,score
                    improved=True
                    accepted+=1
            writer.writerow([attempt+1,count,score,best,improved," ".join(inst.names[i] for i in group)])
            if improved or (attempt+1)%30==0:
                f.flush()
                print(attempt+1,"best",best,"accepted",accepted,"failed",failed,flush=True)
    with (args.output/"local_replay_4orientations.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["macro","x","y","orientation_degrees"])
        w.writerows((m,*p,90*a) for m,p,a in zip(inst.names,xy,angles))
    summary=dict(grid=160,step=72,seed=args.seed,initial_hpwl=initial,accepted=accepted,failed=failed,
        changed_orientations=int((angles!=original_angles).sum()),changed_positions=int(np.any(xy!=original_xy,axis=1).sum()),
        seconds=perf_counter()-start,runs=[dict(strategy="local_replay",orientations=4,
        final_hpwl=best,evaluations=args.attempts)])
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()

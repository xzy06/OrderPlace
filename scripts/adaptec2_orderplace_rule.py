"""Replay the published adaptec2 OrderPlace rule from equations 26-31."""
from math import sqrt

from order_generator import create_context_from_placedb


def adaptive_cluster_entropy_order(db, grid, step):
    ctx = create_context_from_placedb(db, grid, step)
    remaining = set(ctx.remaining_macros)
    names = []
    placed_count = dict.fromkeys(db.net_info, 0)
    sizes = {net: len(data["nodes"]) for net,data in db.net_info.items()}
    cluster = dict.fromkeys(remaining, 0)
    neighborhoods = {name: [] for name in remaining}
    for (a,b),nets in ctx.connectivity.items():
        strength=len(nets)**2
        neighborhoods[a].append((b,strength))
        neighborhoods[b].append((a,strength))

    def score(name):
        degree=db.node_info[name]["degree"]
        if not names:
            return 100*degree + 0.001*db.node_info[name]["area"]
        determined=undetermined=0
        critical=0.
        for net in ctx.node_nets.get(name, ()):
            count=placed_count[net]
            others=sizes[net]-1
            determined+=count
            undetermined+=others-count
            if count:
                critical+=10*count/(others*others)
        entropy=determined/sqrt(undetermined+1)*degree
        return a*critical+b*cluster[name]+c*entropy+d*degree

    while remaining:
        progress=len(names)/len(db.node_info)
        a,b,c,d=(3,5,2,1) if progress<0.3 else ((4,3,4,0.5) if progress<0.7 else (5,2,6,0.2))
        winner=min(remaining,key=lambda name:(-score(name),name))
        remaining.remove(winner)
        names.append(winner)
        for net in ctx.node_nets.get(winner, ()):
            placed_count[net]+=1
        for neighbor,strength in neighborhoods[winner]:
            cluster[neighbor]+=strength
    return names

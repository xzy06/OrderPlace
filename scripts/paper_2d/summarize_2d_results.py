"""Aggregate 2D paper ablations (B1-B4) and wall-clock baseline traces on server."""
import json
from pathlib import Path
import numpy as np

root = Path("/data0/cjy_cxsj/OrderPlace/four-orientation-bench/OrderPlace/result/paper_2d_ablations_20261208")
wc = Path("/data0/cjy_cxsj/OrderPlace/four-orientation-bench/OrderPlace/result/paper_2d_wallclock_20261208")

summary = {"b1": {}, "b2": {}, "b3": {}, "b4": {}, "wallclock": {}}

# B1
for ds in ("adaptec1", "adaptec2", "adaptec3"):
    ad, add = [], []
    for s in (913, 914, 915):
        f = root / "b1" / ds / f"seed{s}" / "result.json"
        if f.exists():
            d = json.loads(f.read_text())["results"]
            ad.append(d["area_desc_restart"]["hpwl"])
            add.append(d["area_deg_desc_restart"]["hpwl"])
    summary["b1"][ds] = {
        "area_desc_mean": float(np.mean(ad)) if ad else None,
        "area_desc_seeds": ad,
        "area_deg_desc_mean": float(np.mean(add)) if add else None,
        "area_deg_desc_seeds": add,
    }

# B2 & B3
for mode in ("b2", "b3"):
    for ds in ("adaptec1", "adaptec2", "adaptec3"):
        bests, top1s, shorts = [], [], []
        for s in (913, 914, 915):
            f = root / mode / ds / f"seed{s}" / "result.json"
            if f.exists():
                d = json.loads(f.read_text())
                bests.append(d["best"]["hpwl"])
                top1s.append(d["finalists"][0]["hpwl"])
                shorts.append(d["finalists"][0]["short_score"])
        summary[mode][ds] = {
            "top12_mean": float(np.mean(bests)) if bests else None,
            "top12_seeds": bests,
            "top1_mean": float(np.mean(top1s)) if top1s else None,
            "top1_seeds": top1s,
            "best_short_mean": float(np.mean(shorts)) if shorts else None,
        }

# B4 adaptec3
b4_stats = {k: {"rho_all24": [], "rho_top16": [], "in_top6": 0, "ranks": []} for k in ("init_only", "low_only", "two_tier")}
for s in (913, 914, 915):
    f = root / "b4" / "adaptec3" / f"seed{s}" / "result.json"
    if f.exists():
        st = json.loads(f.read_text())["stats"]
        for k, v in st.items():
            b4_stats[k]["rho_all24"].append(v["rho_all24"])
            b4_stats[k]["rho_top16"].append(v["rho_top16"])
            b4_stats[k]["in_top6"] += int(v["winner_in_top6"])
            b4_stats[k]["ranks"].append(v["winner_proxy_rank"])
summary["b4"]["adaptec3"] = {
    k: {
        "rho_all24_mean": float(np.mean(v["rho_all24"])) if v["rho_all24"] else None,
        "rho_top16_mean": float(np.mean(v["rho_top16"])) if v["rho_top16"] else None,
        "in_top6": v["in_top6"],
        "ranks": v["ranks"],
    }
    for k, v in b4_stats.items()
}

# Wallclock
for method in ("c2fplace", "egplace"):
    summary["wallclock"][method] = {}
    for ds in ("adaptec1", "adaptec2", "adaptec3"):
        rows = []
        for s in (913, 914, 915):
            f = wc / method / ds / f"seed{s}" / "summary.json"
            if f.exists():
                rows.append(json.loads(f.read_text()))
            else:
                logf = wc / method / ds / f"seed{s}" / "run.log"
                err = logf.read_text().splitlines()[-5:] if logf.exists() else ["missing"]
                rows.append({"seed": s, "missing": True, "tail": err})
        summary["wallclock"][method][ds] = rows

out_path = root / "summary_2d_all.json"
out_path.write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

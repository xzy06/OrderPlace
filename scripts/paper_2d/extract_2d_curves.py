"""Extract Anytime MHPWL-vs-Wall-Clock curves for Ours (Top-1 & Top-12), C2FPlace, and EGPlace."""
import csv
import json
from pathlib import Path
import numpy as np

OP = Path("/data0/cjy_cxsj/OrderPlace/four-orientation-bench/OrderPlace/result")
WC = OP / "paper_2d_wallclock_20261208"
SEEDS = (913, 914, 915)
WORKERS = 6


def load_ours_seed(ds, seed):
    if ds in ("adaptec1", "adaptec2"):
        bayes_path = OP / f"restart_fixed_order_bayes_parent_comparison_20261208/{ds}/restart/seed{seed}/bayes.json"
        long_dir = OP / f"restart_16_484_1500_other7_20261208/{ds}/seed{seed}/long"
    else:
        bayes_path = OP / f"restart_fixed_order_bayes_best_ispd2005_20261208/{ds}/restart/seed{seed}/bayes.json"
        long_dir = OP / f"adaptec3_restart_16_484_1500_20261208/seed{seed}/long"

    rows = json.loads(bayes_path.read_text())
    # Phase 1: batches of 8 evaluated across 6 workers
    t_bo = 0.0
    best = np.inf
    bo_pts = []
    batch = 8
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        # 6 workers executing 8 tasks: approx sum(seconds)/6 (conservative: max(max(s), sum(s)/6))
        secs = [float(r.get("seconds", 0.0)) for r in chunk]
        dt = max(max(secs) if secs else 0.0, sum(secs) / WORKERS)
        t_bo += dt
        for r in chunk:
            sc = r.get("score")
            if sc is not None and float(sc) < best:
                best = float(sc)
        if np.isfinite(best):
            bo_pts.append((t_bo, best))

    # Phase 2: load finalists rank01..rank12
    finalists = []
    for rank in range(1, 13):
        rf = long_dir / f"rank{rank:02d}/result.json"
        if rf.exists():
            finalists.append(json.loads(rf.read_text()))

    # Top-1 curve: bo_pts followed by rank01 curve
    top1_pts = list(bo_pts)
    if finalists:
        r1 = finalists[0]
        cur_best = best
        tot_evals = max(1, int(r1["evaluations"]))
        tot_sec = float(r1["seconds"])
        for ev, sc in r1["curve"]:
            t = t_bo + tot_sec * (ev / tot_evals)
            if float(sc) < cur_best:
                cur_best = float(sc)
            top1_pts.append((t, cur_best))

    # Top-12 curve: 12 finalists scheduled on 6 workers (greedy earliest-finish scheduling)
    top12_pts = list(bo_pts)
    worker_free = [t_bo] * WORKERS
    events = []
    for r in finalists:
        w_idx = int(np.argmin(worker_free))
        t_start = worker_free[w_idx]
        tot_evals = max(1, int(r["evaluations"]))
        tot_sec = float(r["seconds"])
        for ev, sc in r["curve"]:
            events.append((t_start + tot_sec * (ev / tot_evals), float(sc)))
        worker_free[w_idx] = t_start + tot_sec
    events.sort(key=lambda x: x[0])
    cur_best = best
    for t, sc in events:
        if sc < cur_best:
            cur_best = sc
        top12_pts.append((t, cur_best))
    # Add final end point
    t_end12 = max(worker_free) if worker_free else t_bo
    top12_pts.append((t_end12, cur_best))

    return dict(t_bo=t_bo, t_end_top1=top1_pts[-1][0], t_end_top12=t_end12,
                top1=top1_pts, top12=top12_pts)


def load_baseline_trace(method, ds, seed):
    tf = WC / method / ds / f"seed{seed}" / "trace.csv"
    if not tf.exists():
        return None
    pts = []
    with tf.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            b = row.get("best_hpwl", "")
            if not b:
                continue
            pts.append((float(row["wall_seconds"]), float(b)))
    return pts if pts else None


def interpolate_grid(curves, t_grid):
    vals = []
    for pts in curves:
        if not pts:
            continue
        ts = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        # Step-function / right-continuous best-so-far
        out = np.full(len(t_grid), np.nan)
        for j, tg in enumerate(t_grid):
            idx = np.searchsorted(ts, tg, side="right") - 1
            if idx >= 0:
                out[j] = ys[idx]
        vals.append(out)
    if not vals:
        return None
    arr = np.vstack(vals)
    return dict(
        mean=[None if np.isnan(v) else float(v) for v in np.nanmean(arr, axis=0)],
        min=[None if np.isnan(v) else float(v) for v in np.nanmin(arr, axis=0)],
        max=[None if np.isnan(v) else float(v) for v in np.nanmax(arr, axis=0)],
        n_seeds=len(vals),
    )


out = {}
for ds in ("adaptec1", "adaptec2", "adaptec3"):
    ours_seeds = [load_ours_seed(ds, s) for s in SEEDS]
    c2f_seeds = [load_baseline_trace("c2fplace", ds, s) for s in SEEDS]
    eg_seeds = [load_baseline_trace("egplace", ds, s) for s in SEEDS]
    c2f_seeds = [c for c in c2f_seeds if c]
    eg_seeds = [c for c in eg_seeds if c]

    t_max = max(
        [o["t_end_top12"] for o in ours_seeds]
        + ([c[-1][0] for c in c2f_seeds] if c2f_seeds else [0.0])
        + ([e[-1][0] for e in eg_seeds] if eg_seeds else [0.0])
    )
    t_grid = np.linspace(0.0, max(t_max, 60.0), 241)

    out[ds] = dict(
        t_grid=t_grid.tolist(),
        t_bo_mean=float(np.mean([o["t_bo"] for o in ours_seeds])),
        t_end_top1_mean=float(np.mean([o["t_end_top1"] for o in ours_seeds])),
        t_end_top12_mean=float(np.mean([o["t_end_top12"] for o in ours_seeds])),
        ours_top1=interpolate_grid([o["top1"] for o in ours_seeds], t_grid),
        ours_top12=interpolate_grid([o["top12"] for o in ours_seeds], t_grid),
        c2fplace=interpolate_grid(c2f_seeds, t_grid),
        egplace=interpolate_grid(eg_seeds, t_grid),
    )
    print(ds, "t_bo=", round(out[ds]["t_bo_mean"], 1), "t_top12=", round(out[ds]["t_end_top12_mean"], 1),
          "c2f_n=", len(c2f_seeds), "eg_n=", len(eg_seeds))

dest = OP / "paper_2d_ablations_20261208/wallclock_curves_2d.json"
dest.write_text(json.dumps(out))
print("WROTE", dest)

"""Search fixed four-orientation macro orders using comparable short and long evaluations."""
import argparse
import json
import multiprocessing as mp
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from scipy.stats import qmc

import placement_order_ea as engine
from benchmark_orientation_order import get_placedb
from diverse_placement_order_ea import distance
from one_plus_one_placement_order_ea import write_json
from refine_orientation_order import prepare_refiner


def features(dataset, names):
    db = get_placedb(dataset)
    index = {name: i for i, name in enumerate(names)}
    sizes = np.asarray([(db.node_info[n]["x"], db.node_info[n]["y"]) for n in names], dtype=float)
    connections = np.zeros((len(names), len(names)))
    degree = np.zeros(len(names))
    for entry in db.net_info.values():
        ids = [index[name] for name in entry["nodes"]]
        degree[ids] += 1
        if len(ids) > 1:
            connections[np.ix_(ids, ids)] += 1 / (len(ids) - 1)
    np.fill_diagonal(connections, 0)
    area = np.log(sizes.prod(axis=1))
    elongation = np.abs(np.log(sizes[:, 0] / sizes[:, 1]))
    static = np.column_stack((area, elongation, np.log1p(degree)))
    static = (static - static.mean(axis=0)) / static.std(axis=0).clip(1e-8)
    peak = connections.sum(axis=1).max()
    return static, connections / max(peak, 1e-8)


def weighted_order(weights, static, connections):
    weights = np.asarray(weights).reshape(2, 4)
    base_scores = weights[:, :3] @ static.T
    # Comparable scale to the standardized static features.
    selected_strength = np.zeros(len(static))
    remaining = np.ones(len(static), dtype=bool)
    order = np.empty(len(static), dtype=np.int64)
    for step in range(len(order)):
        phase = int(step >= int(0.2 * len(order)))
        score = base_scores[phase] + 3 * weights[phase, 3] * selected_strength
        macro = int(np.argmax(np.where(remaining, score, -np.inf)))
        order[step] = macro
        remaining[macro] = False
        selected_strength += connections[macro]
    return order


def acquisition(weights, scores, options):
    """Mat?rn 5/2 Gaussian process with expected improvement for minimization."""
    y = (scores - np.mean(scores)) / max(float(np.std(scores)), 1.0)
    def kernel(a, b):
        d = np.sqrt(5) * cdist(a, b) / 0.85
        return (1 + d + d*d/3) * np.exp(-d)
    covariance = kernel(weights, weights)
    covariance.flat[::len(weights)+1] += 1e-5
    factor, lower = cho_factor(covariance, lower=True)
    cross = kernel(weights, options)
    mu = cross.T @ cho_solve((factor, lower), y)
    v = solve_triangular(factor, cross, lower=lower)
    sigma = np.sqrt(np.maximum(1 - np.square(v).sum(axis=0), 1e-12))
    improvement = y.min() - mu - 0.01
    z = improvement / sigma
    return improvement * ndtr(z) + sigma * np.exp(-z*z/2) / np.sqrt(2*np.pi)


def prepare(dataset, kernel, orientations=4, kim_lp=True):
    global refine
    bases = engine.prepare(kernel, dataset, orientations)
    refine = (prepare_refiner(dataset, engine.names, engine.grid*engine.step, kernel/"kim_lp_reference.py")
              if kim_lp else None)
    return bases, features(dataset, engine.names)


def short_evaluation(task):
    order, seed = task
    started = perf_counter()
    trial = engine.initialize("short", order, seed, 100)
    engine.advance((trial, 100, False))
    if not np.isfinite(trial.score):
        return dict(score=None, before_lp=None, seconds=perf_counter()-started)
    if refine is None:
        return dict(score=trial.score, before_lp=trial.score, lp_seconds=0.0,
                    seconds=perf_counter()-started)
    _, lp = refine(trial.xy * engine.step, trial.angles, trial.score)
    return dict(score=lp["after"], before_lp=trial.score, lp_seconds=lp["seconds"],
                seconds=perf_counter()-started)


def read_rows(path):
    return json.loads(path.read_text()) if path.exists() else []


def publish_batch(pool, proposals, rows, path, seed, label, evaluate=short_evaluation):
    start = perf_counter()
    results = pool.map(evaluate, [(np.asarray(row["order"]), seed) for row in proposals])
    rows.extend(dict(proposal, **result) for proposal, result in zip(proposals, results, strict=True))
    write_json(path, rows)
    best = min((row["score"] for row in rows if row["score"] is not None), default=None)
    print(label, len(rows), "best", best, "batch_s", round(perf_counter()-start, 1), flush=True)


def weight_search(pool, path, rows, budget, seed, experiment_seed, method, model_features, batch_size,
                  evaluate=short_evaluation):
    stat, conn = model_features
    seen = {tuple(row["order"]) for row in rows}
    while len(rows) < budget:
        count = len(rows)
        rng = np.random.default_rng([experiment_seed, count, 23])
        base = qmc.Sobol(d=8, scramble=True, seed=rng).random_base2(10) * 2 - 1
        measured = [row for row in rows if row["score"] is not None]
        if method == "bayes" and len(measured) >= 8:
            best = min(measured, key=lambda row: row["score"])
            local = np.clip(np.asarray(best["weights"]) + rng.normal(0, 0.2, (256, 8)), -1, 1)
            options = np.vstack((base, local))
            ei = acquisition(np.array([row["weights"] for row in measured]),
                             np.array([row["score"] for row in measured]), options)
        else:
            options, ei = base, np.ones(len(base))
        probes = []
        duplicates = 0
        while len(probes) < min(batch_size, budget - count):
            if ei.max() < 0:
                raise RuntimeError("Proposal pool exhausted before finding unique weighted orders")
            candidate = int(np.argmax(ei))
            weight = options[candidate]
            ei[candidate] = -1
            order = weighted_order(weight, stat, conn).tolist()
            key = tuple(order)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            probes.append(dict(weights=weight.tolist(), order=order, duplicates_since_previous=duplicates))
            duplicates = 0
            # Keep parallel candidates apart so each batch samples several neighborhoods.
            if method == "bayes":
                d2 = np.square(options - weight).sum(axis=1)
                ei *= 1 - np.exp(-d2/0.04)
        publish_batch(pool, probes, rows, path, seed, method, evaluate)


def ea_population(rows):
    population = []
    for row in rows:
        if row["score"] is None:
            continue
        if len(population) < 24:
            population.append(row)
            continue
        neighbors = sorted(range(len(population)), key=lambda i: distance(population[i]["order"], row["order"]))[:3]
        worst = max(neighbors, key=lambda i: population[i]["score"])
        if row["score"] < population[worst]["score"]:
            population[worst] = row
    return population


def ea_search(pool, path, rows, budget, seed, experiment_seed, bases, batch_size):
    seen = {tuple(row["order"]) for row in rows}
    population = ea_population(rows)
    base_orders = list(bases.values())
    while len(rows) < budget:
        offset = len(rows)
        rng = random.Random(experiment_seed * 100000 + offset)
        proposals = []
        for i in range(min(batch_size, budget - offset)):
            index = offset + i
            if index < len(base_orders):
                order = base_orders[index]
                seen.add(tuple(order))
            else:
                if index < 24 or i % 8 >= 6 or not population:
                    parent = base_orders[index % len(base_orders)]
                else:
                    parent = min(rng.sample(population, min(3,len(population))),
                                 key=lambda row: row["score"])["order"]
                order, _ = engine.distinct_child(np.asarray(parent), rng, seen, wide=rng.random() < .2)
            proposals.append(dict(order=order.tolist()))
        start = len(rows)
        publish_batch(pool, proposals, rows, path, seed, "ea")
        # Replay only the updates in this batch.
        population = ea_population(population + rows[start:])


def finalists(rows):
    best = sorted((row for row in rows if row["score"] is not None), key=lambda r: r["score"])[:12]
    if len(best) < 3:
        raise RuntimeError("Fewer than three legal finalists")
    chosen = [best.pop(0)]
    for _ in range(2):
        candidate = max(best, key=lambda row: min(distance(row["order"], other["order"]) for other in chosen))
        chosen.append(candidate)
        best.remove(candidate)
    return chosen


def finish_trial(task, orientations=4, kim_lp=True):
    name, row, test_seed, dataset, root, solver = task
    output = root/f"{name}_{test_seed}"
    report = output/("kim_lp_summary.json" if kim_lp else "summary.json")
    if not report.exists():
        trial = engine.initialize(name, np.asarray(row["order"]), test_seed, 100)
        engine.advance((trial, 60000, True))
        if np.isfinite(trial.score) and not trial.plateau:
            engine.advance((trial, 120000, True))
        if not np.isfinite(trial.score):
            return dict(name=name, score_short=row["score"], converged=False, legal=False)
        staging = root/f".{name}_staging_{test_seed}"
        if staging.exists():
            import tempfile
            staging = Path(tempfile.mkdtemp(prefix=f".{name}_", dir=root))
        engine.report_trial(trial, staging, solver, dataset, orientations, kim_lp)
        (staging/output.name).rename(output)
        staging.rmdir()
    summary, = json.loads((output/"summary.json").read_text())["runs"]
    score_final = json.loads(report.read_text())["after"] if kim_lp else summary["final_hpwl"]
    return dict(name=name, score_short=row["score"], score_final=score_final, legal=True, **summary)


def validate(pool, root, rows, dataset, test_seed, kernel, orientations=4, kim_lp=True):
    root.mkdir(parents=True, exist_ok=True)
    tasks = [(f"candidate_{i}", row, test_seed, dataset, root, kernel/"kim_lp_reference.py")
             for i, row in enumerate(finalists(rows), 1)]
    summaries = []
    for future in as_completed([pool.submit(finish_trial, task, orientations, kim_lp) for task in tasks]):
        summary = future.result()
        summaries.append(summary)
        print("FINAL", root.name, summary, flush=True)
    write_json(root/"finalists.json", sorted(summaries, key=lambda row: row["name"]))


def main():
    app = argparse.ArgumentParser(description=__doc__)
    app.add_argument("--dataset", default="adaptec2", choices=("adaptec1","adaptec2"))
    app.add_argument("--output", required=True, type=Path)
    app.add_argument("--seed", type=int, default=913)
    app.add_argument("--inner-seed", type=int, default=2026)
    app.add_argument("--test-seed", type=int, default=2034)
    app.add_argument("--budget", type=int, default=256)
    app.add_argument("--workers", type=int, default=12)
    app.add_argument("--batch", type=int, default=8)
    app.add_argument("--methods", nargs="+", default=["bayes","random","ea"], choices=("bayes","random","ea"))
    app.add_argument("--orientations", type=int, choices=(1, 4), default=4)
    app.add_argument("--no-lp", action="store_true")
    app.add_argument("--kernel", type=Path, default=Path("prior-kernels"))
    app.add_argument("--skip-finals", action="store_true")
    args = app.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    settings = dict(vars(args), output=str(args.output), kernel=str(args.kernel))
    # Default scoring keeps the original four-orientation checkpoint format.
    if args.orientations == 4:
        settings.pop("orientations")
    if not args.no_lp:
        settings.pop("no_lp")
    settings_path = args.output/"config.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise RuntimeError("Output already contains a different configuration")
    write_json(settings_path, settings)
    bases, model_features = prepare(args.dataset, args.kernel, args.orientations, not args.no_lp)
    print("CPU_READY", args.dataset, args.seed, "orientations", args.orientations, "kim_lp", not args.no_lp, flush=True)
    method_rows = {}
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        if set(args.methods) & {"bayes","random"}:
            path = args.output/"shared32.json"
            common = read_rows(path)
            weight_search(pool, path, common, min(32,args.budget), args.inner_seed, args.seed,
                          "random", model_features, args.batch)
        for method in args.methods:
            path = args.output/f"{method}.json"
            rows = read_rows(path)
            if method == "ea":
                ea_search(pool, path, rows, args.budget, args.inner_seed, args.seed, bases, args.batch)
            else:
                if not rows:
                    rows = common.copy()
                weight_search(pool, path, rows, args.budget, args.inner_seed, args.seed,
                              method, model_features, args.batch)
                write_json(path, rows)
            method_rows[method] = rows
        write_json(args.output/"short_complete.json", {k:len(v) for k,v in method_rows.items()})
        if not args.skip_finals:
            for method, rows in method_rows.items():
                validate(pool, args.output/f"long_{method}", rows, args.dataset, args.test_seed, args.kernel,
                         args.orientations, not args.no_lp)


if __name__ == "__main__":
    main()

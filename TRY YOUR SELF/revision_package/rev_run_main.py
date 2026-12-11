"""
rev_run_main.py  --  MAIN capacity experiment.

For each global instance (8 or 12 bins, 30-40 kg demand, 150 kg truck):
    1. exact CVRP optimum (subset DP)                        [reference]
    2. OR-Tools (fast and guided-local-search)               [established classical solver]
    3. classical sweep split into trips                      [same trips for every method below]
    4. every trip solved by: exact search, nearest neighbour, Simulated Bifurcation,
       standard QAOA, QAOAnsatz (XY mixer)                   [quantum only for trips with >=3 bins]
Everything is timed. Results are appended to a .jsonl file, one line per instance, so a
crashed/interrupted run RESUMES where it stopped (just run the same command again).

Examples
    python rev_run_main.py --bins 8 --n 2 --steps 10        # quick timing test (a few minutes)
    python rev_run_main.py --bins 8                          # full: N_INSTANCES_MAIN[8] instances
    python rev_run_main.py --bins 12
"""
import argparse
import json
import os
import time
import numpy as np

import rev_config as cfg
from rev_instance import generate_instance, sub_matrix, sweep_partition
from rev_classical import exact_cvrp, ortools_cvrp
import rev_trip_solvers as ts


def _np(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def solve_instance(n_bins, seed, steps=None, use_sb=True, use_ortools=True, trip_order=None):
    trip_order = cfg.TRIP_ORDER if trip_order is None else trip_order
    inst = generate_instance(n_bins, seed)
    D, dem = inst["D"], inst["demand"]
    rec = {"seed": seed, "n_bins": n_bins, "demand": dem.tolist(),
           "total_demand": int(dem.sum())}

    # ---- global classical references --------------------------------------------------
    if n_bins <= cfg.EXACT_MAX_BINS:
        t0 = time.perf_counter()
        c, tr = exact_cvrp(D, dem)
        rec["exact_cvrp"] = {"cost": float(c), "trips": tr, "s": time.perf_counter() - t0}
    if use_ortools:
        for mode in ("fast", "gls"):
            r = ortools_cvrp(D, dem, mode)
            if r is not None:
                rec[f"ortools_{mode}"] = {"cost": float(r[0]), "trips": r[1], "s": float(r[2])}

    # ---- classical split into trips -----------------------------------------------------
    t0 = time.perf_counter()
    trips = sweep_partition(inst)
    rec["sweep_s"] = time.perf_counter() - t0
    rec["trips"] = trips
    rec["trip_order"] = trip_order
    order_rng = np.random.default_rng(seed + 31337)
    rec["n_trips"] = len(trips)
    rec["trip_sizes"] = [len(t) for t in trips]

    # ---- solve every trip with every method ---------------------------------------------
    trip_recs = []
    for ti, trip in enumerate(trips):
        if trip_order == "shuffled":      # blind start state for QAOAnsatz (see rev_config.TRIP_ORDER)
            trip = [int(b) for b in order_rng.permutation(trip)]
        Ds = sub_matrix(D, trip)
        k = len(trip)
        tr = {"trip": trip, "k": k, "load": int(dem[trip].sum())}

        t0 = time.perf_counter()
        route, cost = ts.trip_exact(Ds, k)
        tr["exact"] = {"cost": cost, "s": time.perf_counter() - t0}

        t0 = time.perf_counter()
        route, cost = ts.trip_nn(Ds, k)
        tr["nn"] = {"cost": cost, "s": time.perf_counter() - t0}

        if use_sb:
            t0 = time.perf_counter()
            route, cost = ts.trip_sb(Ds, k)
            tr["sb"] = {"cost": cost, "s": time.perf_counter() - t0}

        if k >= cfg.MIN_QUANTUM_TRIP:
            for m in ("std", "ansatz"):
                tr[m] = ts.trip_quantum(Ds, k, m, seed=seed * 100 + ti, steps=steps)
        else:
            tr["std"] = tr["ansatz"] = {"trivial": True}   # <3 bins: nothing to optimise
        trip_recs.append(tr)
    rec["trip_results"] = trip_recs

    # ---- global totals per method (failed trips fall back to nearest neighbour) ---------
    def total(method):
        cost, failed, secs = 0.0, 0, 0.0
        for tr in trip_recs:
            if method in ("exact", "nn", "sb"):
                if method not in tr:
                    return None
                r = tr[method]
                c, s = r["cost"], r["s"]
            else:
                r = tr[method]
                if r.get("trivial"):
                    c, s = tr["exact"]["cost"], tr["exact"]["s"]
                else:
                    c, s = r["best_cost"], r["total_s"]
            if c is None:
                failed += 1
                c = tr["nn"]["cost"]
            cost += c
            secs += s
        return {"cost": cost, "failed_trips": failed, "s": secs + rec["sweep_s"]}
    rec["totals"] = {m: total(m) for m in ("exact", "nn", "sb", "std", "ansatz")}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--n", type=int, default=None, help="number of instances (default from config)")
    ap.add_argument("--steps", type=int, default=None, help="override Adam steps (quick tests)")
    ap.add_argument("--no-sb", action="store_true")
    ap.add_argument("--no-ortools", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--trip-order", choices=["shuffled", "sweep"], default=cfg.TRIP_ORDER,
                    help="shuffled = fair (default); sweep = QAOAnsatz warm start from the sweep order")
    a = ap.parse_args()

    n_inst = a.n if a.n is not None else cfg.N_INSTANCES_MAIN[a.bins]
    out = a.out or (f"results_main_{a.bins}bins_shuffled.jsonl" if a.trip_order == "shuffled"
                    else f"results_main_{a.bins}bins.jsonl")
    use_sb = not a.no_sb
    if use_sb and not ts.sb_available():
        print("WARNING: Simulated Bifurcation skipped. Reason -> " + str(ts.SB_ERROR))
        print("         fix:  pip install torch simulated-bifurcation   then restart this command")
        use_sb = False

    done = set()
    if os.path.exists(out):
        with open(out) as f:
            for line in f:
                done.add(json.loads(line)["seed"])
    seeds = [cfg.BASE_SEED + i for i in range(n_inst)]
    todo = [s for s in seeds if s not in done]
    print(f"{a.bins} bins: {len(done)} done, {len(todo)} to run -> {out}")

    t_start = time.time()
    for j, seed in enumerate(todo):
        t0 = time.time()
        rec = solve_instance(a.bins, seed, steps=a.steps, use_sb=use_sb, use_ortools=not a.no_ortools,
                             trip_order=a.trip_order)
        with open(out, "a") as f:
            f.write(json.dumps(rec, default=_np) + "\n")
        el = time.time() - t0
        avg = (time.time() - t_start) / (j + 1)
        eta = avg * (len(todo) - j - 1) / 60
        tot = rec["totals"]
        ex = rec.get("exact_cvrp", {}).get("cost")
        print(f"[{j+1}/{len(todo)}] seed={seed} trips={rec['trip_sizes']} "
              f"exact={'-' if ex is None else f'{ex:.2f}'} "
              f"sweep+exact={tot['exact']['cost']:.2f} std={tot['std']['cost']:.2f}"
              f"(fail {tot['std']['failed_trips']}) ansatz={tot['ansatz']['cost']:.2f}"
              f"(fail {tot['ansatz']['failed_trips']})  {el:.0f}s  ETA {eta:.0f} min", flush=True)
    print("done.")


if __name__ == "__main__":
    main()

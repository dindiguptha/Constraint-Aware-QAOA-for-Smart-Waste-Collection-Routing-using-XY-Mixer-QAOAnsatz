"""
rev_smoke_test.py  --  runs in ~1-3 minutes with tiny settings. Run it FIRST:
        python rev_smoke_test.py
It checks the new code against independent brute force and against YOUR original decoders
(stage3 decode_solution / stage5 decode_bitstring), so a typo shows up here, not after hours.
"""
import itertools
import math
import os
import subprocess
import sys
import tempfile
import time
import numpy as np

import rev_config as cfg
from rev_instance import generate_instance, sub_matrix, sweep_partition, route_cost
from rev_classical import exact_cvrp, ortools_cvrp
import rev_trip_solvers as ts
from stage3_qubo import decode_solution
from stage5_qaoansatz import decode_bitstring

HERE = os.path.dirname(os.path.abspath(__file__))
results = []


def check(name, cond, extra=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}", flush=True)


def brute_cvrp(D, dem, cap, max_stops):
    """Independent check: best permutation x best way to cut it into consecutive trips."""
    n = len(dem)
    best = math.inf
    for perm in itertools.permutations(range(n)):
        # DP over cut points
        f = [math.inf] * (n + 1)
        f[0] = 0.0
        for i in range(n):
            if f[i] == math.inf:
                continue
            load = 0
            for j in range(i, min(n, i + max_stops)):
                load += dem[perm[j]]
                if load > cap:
                    break
                route = [0] + [perm[x] + 1 for x in range(i, j + 1)] + [0]
                c = sum(D[route[q]][route[q + 1]] for q in range(len(route) - 1))
                f[j + 1] = min(f[j + 1], f[i] + c)
        best = min(best, f[n])
    return best


def main():
    t_all = time.time()
    print("== 1. instances and sweep split ==")
    ok_inst = True
    for seed in range(5):
        for nb in (4, 8, 12):
            inst = generate_instance(nb, seed)
            trips = sweep_partition(inst)
            flat = sorted(b for t in trips for b in t)
            ok_inst &= flat == list(range(nb))
            ok_inst &= all(inst["demand"][t].sum() <= cfg.TRUCK_CAPACITY_KG for t in trips)
            ok_inst &= all(len(t) <= cfg.MAX_TRIP_BINS for t in trips)
            ok_inst &= (inst["demand"].min() >= 30 and inst["demand"].max() <= 40) or cfg.FILL_RANGE != (0.6, 0.8)
    check("every bin in exactly one trip, loads <= capacity, trips <= 4 bins", ok_inst)
    inst = generate_instance(8, 1)
    check("capacity is binding (total demand > one truck)", inst["demand"].sum() > cfg.TRUCK_CAPACITY_KG,
          f"(total {inst['demand'].sum()} kg)")

    print("\n== 2. exact CVRP vs independent brute force vs OR-Tools ==")
    for seed in (11, 12, 13):
        inst = generate_instance(6, seed)
        c, tr = exact_cvrp(inst["D"], inst["demand"])
        b = brute_cvrp(inst["D"], inst["demand"], cfg.TRUCK_CAPACITY_KG, cfg.MAX_TRIP_BINS)
        check(f"exact_cvrp == brute force (6 bins, seed {seed})", abs(c - b) < 1e-9, f"({c:.4f} vs {b:.4f})")
        r = ortools_cvrp(inst["D"], inst["demand"], "gls", gls_seconds=1)
        if r is None:
            print("[SKIP] OR-Tools not installed (pip install ortools)")
        else:
            check(f"OR-Tools GLS within 0.5% of exact (seed {seed})", r[0] <= c * 1.005 + 1e-9 and r[0] >= c - 1e-6,
                  f"({r[0]:.4f} vs {c:.4f})")
        sw = sum(ts.trip_exact(sub_matrix(inst["D"], t), len(t))[1] for t in sweep_partition(inst))
        check(f"sweep+exact >= exact optimum (seed {seed})", sw >= c - 1e-9)

    print("\n== 3. quantum trip solver vs YOUR original decoders ==")
    inst4 = generate_instance(4, 3)
    D4 = inst4["D"]
    for method in ("std", "ansatz"):
        r = ts.trip_quantum(D4, 4, method, steps=3, debug=True)
        k, n_w = 4, 16
        w2v = {w: v for v, w in r["_var_to_wire"].items()}
        feas_orig = 0
        for idx in r["_sample_idx"]:
            bstr = format(int(idx), f"0{n_w}b")
            if method == "std":
                route = decode_solution({w2v[i]: int(b) for i, b in enumerate(bstr)}, k)
            else:
                route = decode_bitstring(bstr, w2v, k)
            if route is not None and len(set(route[1:-1])) == k:
                feas_orig += 1
        check(f"{method}: DECODED-feasible count == original-decoder count",
              abs(100 * feas_orig / cfg.SHOTS - r["shot_feas_dec"]) < 1e-9, f"({feas_orig}/{cfg.SHOTS})")
        # strict count by an independent route: bitstring is a permutation matrix
        strict_cnt = 0
        for idx in r["_sample_idx"]:
            bstr = format(int(idx), f"0{n_w}b")
            M = np.zeros((k, k), dtype=int)           # M[i][p]
            for w, bit in enumerate(bstr):
                i, pp = w2v[w][2:-1].split("][")
                M[int(i)][int(pp)] = int(bit)
            strict_cnt += int((M.sum(0) == 1).all() and (M.sum(1) == 1).all())
        check(f"{method}: STRICT-feasible count == independent permutation-matrix count",
              abs(100 * strict_cnt / cfg.SHOTS - r["shot_feas"]) < 1e-9, f"({strict_cnt}/{cfg.SHOTS})")
        check(f"{method}: probabilities sum to 1", abs(r["_probs"].sum() - 1) < 1e-9)
        check(f"{method}: strict <= decoded feasibility", r["p_feas"] <= r["p_feas_dec"] + 1e-9)
        check(f"{method}: p_feas <= p_row_ok", r["p_feas"] <= r["p_row_ok"] + 1e-9,
              f"(feas {r['p_feas']:.3f}%, row-ok {r['p_row_ok']:.3f}%)")
        if method == "ansatz":
            check("ansatz: row constraint holds with probability 100% (XY mixer guarantee)",
                  abs(r["p_row_ok"] - 100) < 1e-6)
        # exact best route equals brute-force optimum
        _, bc = ts.trip_exact(D4, 4)
        check(f"{method}: trip optimum matches brute force", abs(r["opt_cost"] - bc) < 1e-9)
        check(f"{method}: sampled best route is a valid route and cost >= optimum",
              r["best_cost"] is None or (r["best_cost"] >= bc - 1e-9))

    print("\n== 4. 3-bin trip (9 qubits), random init, COBYLA, depth 3 ==")
    inst3 = generate_instance(3, 4)
    for method in ("std", "ansatz"):
        r = ts.trip_quantum(inst3["D"], 3, method, p=3, init="random", optimizer="adam", steps=3, seed=5)
        check(f"{method}: 3 bins / p=3 / random init runs", 0 <= r["p_feas"] <= 100, f"(feas {r['p_feas']:.2f}%)")
        old = cfg.COBYLA_MAXITER
        cfg.COBYLA_MAXITER = 8
        r = ts.trip_quantum(inst3["D"], 3, method, p=2, init="fixed", optimizer="cobyla", seed=5)
        cfg.COBYLA_MAXITER = old
        check(f"{method}: COBYLA runs", 0 <= r["p_feas"] <= 100)
    rs_, ra_ = ts.trip_quantum(D4, 4, "std", steps=1), ts.trip_quantum(D4, 4, "ansatz", steps=1)
    check("baselines (4 bins): std strict 0.0366%, std decoded 2.3438%, ansatz 9.375%",
          abs(rs_["base_feas"] - 100 * 24 / 65536) < 1e-9 and abs(rs_["base_feas_dec"] - 2.34375) < 1e-9
          and abs(ra_["base_feas"] - 9.375) < 1e-9 and abs(ra_["base_feas_dec"] - 9.375) < 1e-9)

    print("\n== 5. classical trip solvers ==")
    r_nn, c_nn = ts.trip_nn(D4, 4)
    r_ex, c_ex = ts.trip_exact(D4, 4)
    check("nearest neighbour >= exact", c_nn >= c_ex - 1e-9)
    if ts.sb_available():
        rs, cs = ts.trip_sb(D4, 4)
        check("Simulated Bifurcation returns a valid route >= exact", rs is not None and cs >= c_ex - 1e-9,
              f"({cs})")
    else:
        print("[SKIP] torch / simulated-bifurcation not installed here (your machine has them)")

    print("\n== 6. end-to-end: main runner, ablation runner, both analysis scripts (tiny settings) ==")
    import rev_run_main as rm
    rec = rm.solve_instance(8, cfg.BASE_SEED, steps=3, use_sb=ts.sb_available())
    check("solve_instance returns totals for all methods",
          all(rec["totals"][m] is not None for m in (["exact", "nn", "std", "ansatz"])))
    rec2 = rm.solve_instance(8, cfg.BASE_SEED, steps=2, use_sb=False, use_ortools=False, trip_order="sweep")
    check("trip_order='sweep' keeps the angular order, 'shuffled' changes it",
          rec2["trip_results"][0]["trip"] == rec2["trips"][0] and
          any(a["trip"] != b for a, b in zip(rec["trip_results"], rec["trips"])))
    check("sweep+exact total >= exact CVRP optimum", rec["totals"]["exact"]["cost"] >= rec["exact_cvrp"]["cost"] - 1e-9)
    check("quantum totals >= sweep+exact (cannot beat the exact order)",
          rec["totals"]["std"]["cost"] >= rec["totals"]["exact"]["cost"] - 1e-9 and
          rec["totals"]["ansatz"]["cost"] >= rec["totals"]["exact"]["cost"] - 1e-9)

    tmp = tempfile.mkdtemp()
    env = dict(os.environ, PYTHONPATH=HERE + os.pathsep + os.environ.get("PYTHONPATH", ""))
    def run(args):
        p = subprocess.run([sys.executable] + args, cwd=tmp, env=env, capture_output=True, text=True)
        return p.returncode, (p.stdout + p.stderr)[-1500:]
    rc, o = run([os.path.join(HERE, "rev_run_main.py"), "--bins", "8", "--n", "3", "--steps", "3", "--trip-order", "shuffled"])
    check("rev_run_main.py runs", rc == 0, "" if rc == 0 else o)
    rc, o = run([os.path.join(HERE, "rev_run_main.py"), "--bins", "8", "--n", "4", "--steps", "3", "--trip-order", "shuffled"])
    check("rev_run_main.py RESUMES (only 1 new instance)", rc == 0 and "3 done, 1 to run" in o, "" if rc == 0 else o)
    rc, o = run([os.path.join(HERE, "rev_analyze_main.py"), "--bins", "8", "--tag", "_shuffled"])
    check("rev_analyze_main.py runs", rc == 0, "" if rc == 0 else o)
    print("   ...analysis excerpt:\n   " + "\n   ".join(open(os.path.join(tmp, "analysis_main_8bins_shuffled.txt")).read().splitlines()[:14]))

    # ablation with a shrunken grid
    code = ("import sys, rev_config as c; c.ABL_LAYERS=[1,2]; c.COBYLA_MAXITER=6; "
            "import rev_run_ablation as a; sys.argv=['x','--n','2','--steps','2']; a.main()")
    rc, o = run(["-c", code])
    check("rev_run_ablation.py runs (shrunken grid)", rc == 0, "" if rc == 0 else o)
    rc, o = run([os.path.join(HERE, "rev_analyze_ablation.py")])
    check("rev_analyze_ablation.py runs", rc == 0, "" if rc == 0 else o)

    print(f"\n{sum(results)}/{len(results)} checks passed in {time.time()-t_all:.0f}s")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()

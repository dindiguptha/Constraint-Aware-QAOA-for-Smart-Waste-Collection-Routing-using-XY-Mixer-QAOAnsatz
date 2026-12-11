"""
rev_compare_runs.py -- compare two complete runs of the main study and the ablation (e.g. Colab vs Kaggle).

    python rev_compare_runs.py results/camera_ready results/replication_kaggle

Prints the largest difference of every circuit metric, whether Simulated Bifurcation and the exact solver agree,
how many OR-Tools guided-local-search costs differ (its 1 s limit makes it machine dependent) and the timings.
"""
import json, sys
import numpy as np

def load(p): return [json.loads(l) for l in open(p)]

dA, dB = sys.argv[1], sys.argv[2]
print(f"Comparing {dA}  (A)  with  {dB}  (B)\n")
for nb in (8, 12):
    A = load(f"{dA}/results_main_{nb}bins_shuffled.jsonl"); B = load(f"{dB}/results_main_{nb}bins_shuffled.jsonl")
    same = all([t["trip"] for t in a["trip_results"]] == [t["trip"] for t in b["trip_results"]] for a, b in zip(A, B))
    d = {k: 0.0 for k in ("p_feas_dec", "p_opt_dec", "p_feas", "p_opt", "e_final")}
    route_diff = sb_fail = 0; sb_diff = 0.0
    sb_fail = [0, 0]
    for a, b in zip(A, B):
        for ta, tb in zip(a["trip_results"], b["trip_results"]):
            if ta["ansatz"].get("trivial"):
                continue
            for m in ("std", "ansatz"):
                for k in d:
                    d[k] = max(d[k], abs(ta[m][k] - tb[m][k]))
                ca, cb = ta[m]["best_cost"], tb[m]["best_cost"]
                route_diff += (ca is None) != (cb is None) or (ca is not None and abs(ca - cb) > 1e-9)
            sa, sb = ta["sb"]["cost"], tb["sb"]["cost"]
            sb_fail[0] += sa is None; sb_fail[1] += sb is None
            if sa is not None and sb is not None:
                sb_diff = max(sb_diff, abs(sa - sb))
    ex = max(abs(a["exact_cvrp"]["cost"] - b["exact_cvrp"]["cost"]) for a, b in zip(A, B))
    gls = [(a["seed"], a["ortools_gls"]["cost"], b["ortools_gls"]["cost"]) for a, b in zip(A, B)
           if abs(a["ortools_gls"]["cost"] - b["ortools_gls"]["cost"]) > 1e-9]
    print(f"{nb} bins ({len(A)} instances): same instances and trips: {same}")
    print("  largest circuit-metric difference (percentage points):", {k: float(f"{v:.1e}") for k, v in d.items()})
    print(f"  best-of-500 routes that differ: {route_diff}; Simulated Bifurcation failures A/B: {sb_fail}, largest SB cost difference {sb_diff:.1e}")
    print(f"  exact CVRP: largest difference {ex:.1e}; OR-Tools GLS costs that differ: {len(gls)} of {len(A)} {gls}")
    print(f"  median QAOAnsatz time per instance: A {np.median([a['totals']['ansatz']['s'] for a in A]):.1f} s, B {np.median([b['totals']['ansatz']['s'] for b in B]):.1f} s\n")
A = {r["key"]: r for r in load(f"{dA}/results_ablation.jsonl")}; B = {r["key"]: r for r in load(f"{dB}/results_ablation.jsonl")}
print(f"ablation ({len(A)} runs): same runs: {set(A) == set(B)}; largest difference of decoded feasibility "
      f"{max(abs(A[k]['p_feas_dec'] - B[k]['p_feas_dec']) for k in A):.1e} pp, of optimal-route probability "
      f"{max(abs(A[k]['p_opt_dec'] - B[k]['p_opt_dec']) for k in A):.1e} pp")

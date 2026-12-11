"""
rev_extra_stats.py -- the remaining numbers quoted in the paper that rev_analyze_main.py does not print.

  * per-trip distribution of the QAOAnsatz optimal-route probability (median, share of trips above 5% / 20%)
  * normalized excess cost of valid routes (0 = always optimal, 1 = as costly as a random valid route)
  * Table IV: all five methods on the four-bin trips (gap, share optimal, no valid route, median time)

    python rev_extra_stats.py --tag _shuffled            # reads results_main_8bins_shuffled.jsonl and ..._12bins_...
    python rev_extra_stats.py --tag _shuffled --dir results/camera_ready
"""
import argparse, itertools, json, os
import numpy as np
from rev_instance import generate_instance, sub_matrix, route_cost
import rev_config as cfg


def perm_costs(D, k):
    return np.array([route_cost([0] + [i + 1 for i in p] + [0], D) for p in itertools.permutations(range(k))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_shuffled")
    ap.add_argument("--dir", default=".")
    a = ap.parse_args()
    all_trips = []
    for nb in (8, 12):
        path = os.path.join(a.dir, f"results_main_{nb}bins{a.tag}.jsonl")
        if not os.path.exists(path):
            print("missing", path); continue
        rows = [json.loads(l) for l in open(path)]
        popt, base, ex = [], [], {"std": [], "ansatz": []}
        for r in rows:
            inst = generate_instance(nb, r["seed"])
            for tr in r["trip_results"]:
                if tr["ansatz"].get("trivial"):
                    continue
                if tr["k"] == 4:
                    all_trips.append(tr)
                popt.append(tr["ansatz"]["p_opt_dec"]); base.append(tr["ansatz"]["base_opt_dec"])
                pc = perm_costs(sub_matrix(inst["D"], tr["trip"]), tr["k"])
                for m in ("std", "ansatz"):
                    mfc = tr[m]["mean_feasible_cost"]
                    if mfc is not None:
                        ex[m].append((mfc - pc.min()) / (pc.mean() - pc.min()))
        popt = np.array(popt)
        print(f"--- {nb} bins: {len(popt)} quantum trips")
        print(f"  QAOAnsatz P(optimal) per trip: median {np.median(popt):.2f}%  (random baseline {np.mean(base):.2f}%), "
              f"trips above 5%: {100*np.mean(popt > 5):.0f}%, above 20%: {100*np.mean(popt > 20):.0f}%")
        print(f"  normalized excess cost of valid routes: Std QAOA mean {np.mean(ex['std']):.2f}, QAOAnsatz mean {np.mean(ex['ansatz']):.2f}")
    if all_trips:
        print(f"\nTable IV: all methods on the {len(all_trips)} four-bin trips")
        print(f"{'method':24s} {'gap %':>7s} {'optimal %':>10s} {'no valid':>9s} {'median s':>10s}")
        for name, gc, gs in [("Exact (brute force)", lambda t: t["exact"]["cost"], lambda t: t["exact"]["s"]),
                             ("Nearest neighbor", lambda t: t["nn"]["cost"], lambda t: t["nn"]["s"]),
                             ("Simulated Bifurcation", lambda t: t["sb"]["cost"], lambda t: t["sb"]["s"]),
                             ("Standard QAOA", lambda t: t["std"]["best_cost"], lambda t: t["std"]["total_s"]),
                             ("QAOAnsatz", lambda t: t["ansatz"]["best_cost"], lambda t: t["ansatz"]["total_s"])]:
            gaps, opt, fail, secs = [], 0, 0, []
            for t in all_trips:
                c, ex_c = gc(t), t["exact"]["cost"]
                secs.append(gs(t))
                if c is None:
                    fail += 1; continue
                gaps.append(100 * (c - ex_c) / ex_c); opt += abs(c - ex_c) < cfg.COST_TOL
            print(f"{name:24s} {np.mean(gaps):7.2f} {100*opt/len(all_trips):10.1f} {fail:9d} {np.median(secs):10.4g}")


if __name__ == "__main__":
    main()

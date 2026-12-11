"""
rev_analyze_main.py  --  paired, instance-level statistics + cost/runtime tables.

    python rev_analyze_main.py --bins 8
    python rev_analyze_main.py --bins 12

Unit of analysis = ONE global instance (its quantum trips are averaged). So n = number of
instances (30), never "instances x batches". Feasibility / P(optimal) are EXACT
probabilities of the trained circuit, so there is no shot noise to pool either.
Outputs: analysis_main_<bins>bins.txt, main_<bins>bins_instances.csv, two PNG figures.
"""
import argparse
import csv
import json
import math
import numpy as np
from scipy import stats

import rev_config as cfg

LINES = []


def out(s=""):
    print(s)
    LINES.append(s)


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def instance_metrics(rec):
    q = [tr for tr in rec["trip_results"] if not tr["std"].get("trivial")]
    if not q:
        return None
    def mean(m, key):
        return float(np.mean([tr[m][key] for tr in q]))
    def hit(m):   # best-of-SHOTS route equals the trip optimum
        return float(np.mean([(tr[m]["best_cost"] is not None and
                               tr[m]["best_cost"] <= tr["exact"]["cost"] + cfg.COST_TOL) for tr in q])) * 100
    return {
        "seed": rec["seed"], "n_quantum_trips": len(q),
        # DEC = paper definition (decoded route valid); STRICT = permutation matrix (all constraints)
        "feas_std": mean("std", "p_feas_dec"), "feas_ans": mean("ansatz", "p_feas_dec"),
        "popt_std": mean("std", "p_opt_dec"), "popt_ans": mean("ansatz", "p_opt_dec"),
        "base_feas_std": mean("std", "base_feas_dec"), "base_feas_ans": mean("ansatz", "base_feas_dec"),
        "base_popt_std": mean("std", "base_opt_dec"), "base_popt_ans": mean("ansatz", "base_opt_dec"),
        "sfeas_std": mean("std", "p_feas"), "sfeas_ans": mean("ansatz", "p_feas"),
        "sbase_feas_std": mean("std", "base_feas"), "sbase_feas_ans": mean("ansatz", "base_feas"),
        "rowok_std": mean("std", "p_row_ok"), "rowok_ans": mean("ansatz", "p_row_ok"),
        "hit_std": hit("std"), "hit_ans": hit("ansatz"),
    }


def paired_report(name, a, b, label_a, label_b, unit="%"):
    """b - a, paired over instances."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    n = len(d)
    out(f"\n{name}  (n = {n} instances)")
    out(f"  {label_a}: mean {a.mean():.3f}{unit}  SD {a.std(ddof=1):.3f}   |   "
        f"{label_b}: mean {b.mean():.3f}{unit}  SD {b.std(ddof=1):.3f}")
    ratio = b.mean() / a.mean() if a.mean() > 0 else float("nan")
    out(f"  mean paired difference ({label_b} - {label_a}): {d.mean():.3f}{unit}   ratio of means: {ratio:.2f}x")
    t, pt = stats.ttest_rel(b, a)
    out(f"  paired t-test:      t = {t:.3f}, p = {pt:.3e}")
    try:
        w, pw = stats.wilcoxon(b, a)
        out(f"  Wilcoxon signed-rank: W = {w:.1f}, p = {pw:.3e}")
    except ValueError:
        out("  Wilcoxon signed-rank: not defined (all differences are zero)")
    rng = np.random.default_rng(42)
    boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(10000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    out(f"  bootstrap 95% CI of mean difference (resampling instances): [{lo:.3f}, {hi:.3f}]{unit}")
    sd = d.std(ddof=1)
    out(f"  effect size (Cohen's d_z): {d.mean()/sd:.2f}" if sd > 0 else "  effect size: n/a")
    wins = int((d > 0).sum())
    nz = int((d != 0).sum())
    if nz:
        sp = stats.binomtest(wins, nz, 0.5).pvalue
        out(f"  {label_b} higher in {wins}/{n} instances (sign test p = {sp:.3e})")


def vs_baseline(name, obs, base, label):
    obs, base = np.asarray(obs, float), np.asarray(base, float)
    d = obs - base
    out(f"\n{name}: {label} vs uniform random sampling of ITS OWN search space")
    out(f"  observed mean {obs.mean():.3f}%   random-sampling baseline {base.mean():.3f}%   "
        f"enrichment {obs.mean()/base.mean():.2f}x")
    try:
        w, pw = stats.wilcoxon(obs, base)
        out(f"  Wilcoxon (observed vs baseline, paired): p = {pw:.3e}  "
            f"[observed higher in {int((d>0).sum())}/{len(d)} instances]")
    except ValueError:
        out("  Wilcoxon: not defined")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--file", default=None)
    ap.add_argument("--tag", default="", help="use _shuffled for the shuffled-order run")
    a = ap.parse_args()
    path = a.file or f"results_main_{a.bins}bins{a.tag}.jsonl"
    recs = load(path)
    out(f"=== MAIN STUDY ANALYSIS: {a.bins} bins, {len(recs)} instances ({path}) ===")
    out(f"capacity {cfg.TRUCK_CAPACITY_KG} kg, fill range {cfg.FILL_RANGE}, "
        f"traffic={'on ' + str(cfg.TRAFFIC_FACTOR_RANGE) if cfg.USE_TRAFFIC else 'off'}, "
        f"p={cfg.LAYERS}, init={cfg.INIT}, optimiser={cfg.OPTIMIZER}")
    sizes = [s for r in recs for s in r["trip_sizes"]]
    out(f"trips: {len(sizes)} total, sizes {dict((k, sizes.count(k)) for k in sorted(set(sizes)))}; "
        f"mean trips per instance {np.mean([r['n_trips'] for r in recs]):.2f}")

    ms = [m for m in (instance_metrics(r) for r in recs) if m]
    out(f"instances with >=1 quantum trip (>= {cfg.MIN_QUANTUM_TRIP} bins): {len(ms)}")
    col = lambda k: [m[k] for m in ms]

    # ---------------- 1. reliability (the paper's feasibility claim, now paired) ----------
    out("\n" + "=" * 70 + "\n1. RELIABILITY OF THE CIRCUITS (exact probabilities, paired by instance)\n" + "=" * 70)
    out("Two definitions of 'feasible' (both exact probabilities):")
    out("  DECODED = the paper's definition (the original decoders accept the sample as a valid route;")
    out("            for Std QAOA they silently ignore extra 1s in a position, so this is lenient)")
    out("  STRICT  = the bitstring is a permutation matrix (satisfies every QUBO constraint)")
    paired_report("Feasibility, DECODED (paper definition)", col("feas_std"), col("feas_ans"), "Std QAOA", "QAOAnsatz")
    paired_report("Feasibility, STRICT", col("sfeas_std"), col("sfeas_ans"), "Std QAOA", "QAOAnsatz")
    paired_report("Probability of sampling an OPTIMAL route (decoded)", col("popt_std"), col("popt_ans"), "Std QAOA", "QAOAnsatz")
    out(f"\nRow constraint held (exact prob.): Std QAOA {np.mean(col('rowok_std')):.2f}%   "
        f"QAOAnsatz {np.mean(col('rowok_ans')):.2f}%   (XY mixer should be 100% by construction)")

    out("\n" + "=" * 70 + "\n2. IS IT BETTER THAN RANDOM SAMPLING?  (important for interpreting the 5x claim)\n" + "=" * 70)
    out("Std QAOA searches all 2^(k^2) bitstrings; QAOAnsatz only the k^k states that already satisfy the row")
    out("constraint. So even a RANDOM sample from the QAOAnsatz space is far more often feasible. Compare each")
    out("circuit against random sampling of its own space:")
    vs_baseline("Feasibility (decoded), Std QAOA", col("feas_std"), col("base_feas_std"), "Std QAOA")
    vs_baseline("Feasibility (decoded), QAOAnsatz", col("feas_ans"), col("base_feas_ans"), "QAOAnsatz")
    vs_baseline("Feasibility (strict), Std QAOA", col("sfeas_std"), col("sbase_feas_std"), "Std QAOA")
    vs_baseline("P(optimal, decoded), Std QAOA", col("popt_std"), col("base_popt_std"), "Std QAOA")
    vs_baseline("P(optimal, decoded), QAOAnsatz", col("popt_ans"), col("base_popt_ans"), "QAOAnsatz")
    out(f"\nBest-of-{cfg.SHOTS}-shots equals the trip optimum (paper-style 'best route found'): "
        f"Std QAOA {np.mean(col('hit_std')):.1f}% of trips, QAOAnsatz {np.mean(col('hit_ans')):.1f}% of trips")


    # ---------------- 2b. start-state diagnostic ---------------------------------------------
    from rev_instance import generate_instance, sub_matrix, route_cost
    out("\n" + "=" * 70 + "\n2b. IS THE QAOAnsatz START STATE INFORMATIVE?\n" + "=" * 70)
    out(f"trip order given to the circuits: {recs[0].get('trip_order', 'sweep (older file)')}")
    out("QAOAnsatz starts from the identity permutation of the trip's bin list. If that route is already")
    out("optimal, a circuit that barely moves away from its start looks 'good'. Random order: 8.3% (2 of 24).")
    n_t = n_opt = 0
    po_s, po_o = [], []
    for r in recs:
        inst = generate_instance(r["n_bins"], r["seed"])
        for tr in r["trip_results"]:
            if tr["ansatz"].get("trivial"):
                continue
            Ds = sub_matrix(inst["D"], tr["trip"])
            k = tr["k"]
            at_opt = route_cost(list(range(k + 1)) + [0], Ds) <= tr["exact"]["cost"] + cfg.COST_TOL
            n_t += 1
            n_opt += at_opt
            (po_s if at_opt else po_o).append(tr["ansatz"]["p_opt_dec"])
    out(f"start-state route already optimal in {n_opt}/{n_t} quantum trips = {100*n_opt/n_t:.1f}%")
    if po_s:
        out(f"  QAOAnsatz P(optimal) on those trips: {np.mean(po_s):.2f}%  (n={len(po_s)})")
    if po_o:
        out(f"  QAOAnsatz P(optimal) on all other trips: {np.mean(po_o):.2f}%  (n={len(po_o)})  "
            f"-> {np.mean(po_o)/np.mean(col('base_popt_ans')):.2f}x random sampling")

    # ---------------- 3. solution quality -------------------------------------------------
    out("\n" + "=" * 70 + "\n3. SOLUTION QUALITY (total route cost, whole instance)\n" + "=" * 70)
    have_exact = all("exact_cvrp" in r for r in recs)
    methods = [("exact_cvrp", "Exact CVRP optimum (subset DP)"), ("ortools_fast", "OR-Tools (fast)"),
               ("ortools_gls", f"OR-Tools (GLS {cfg.OR_TOOLS_GLS_SECONDS}s)"),
               ("exact", "Sweep split + exact trips"), ("nn", "Sweep split + nearest neighbour"),
               ("sb", "Sweep split + Simulated Bifurcation"),
               ("std", "Sweep split + Standard QAOA"), ("ansatz", "Sweep split + QAOAnsatz")]
    def cost_of(r, key):
        if key in ("exact_cvrp", "ortools_fast", "ortools_gls"):
            return r.get(key, {}).get("cost")
        t = r["totals"].get(key)
        return None if t is None else t["cost"]
    ref = {}
    for r in recs:
        if have_exact:
            ref[r["seed"]] = r["exact_cvrp"]["cost"]
        else:
            ref[r["seed"]] = min(c for c in (cost_of(r, k) for k, _ in methods) if c is not None)
    out(f"gap = (cost - reference)/reference, reference = "
        f"{'exact CVRP optimum' if have_exact else 'best cost found by any method'}")
    out(f"{'method':42s} {'n':>3s} {'mean gap':>9s} {'median':>8s} {'max':>8s} {'= sweep+exact':>14s} {'failed trips':>13s}")
    rows = []
    for key, label in methods:
        gaps, same, fails, n = [], 0, 0, 0
        for r in recs:
            c = cost_of(r, key)
            if c is None:
                continue
            n += 1
            gaps.append(100 * (c - ref[r["seed"]]) / ref[r["seed"]])
            same += abs(c - r["totals"]["exact"]["cost"]) < 1e-6
            if key in r["totals"] and r["totals"][key]:
                fails += r["totals"][key]["failed_trips"]
        if n:
            out(f"{label:42s} {n:3d} {np.mean(gaps):8.2f}% {np.median(gaps):7.2f}% {np.max(gaps):7.2f}% "
                f"{100*same/n:13.0f}% {fails:13d}")
            rows.append((label, n, np.mean(gaps)))
    out("'= sweep+exact' = share of instances where the method found the best possible ordering for the SAME trips.")
    out("The gap of 'Sweep split + exact trips' alone is the loss caused by the classical split (partition loss);")
    out("any extra gap of a method below it is sequencing loss. A quantum solver can never beat 'sweep + exact'.")

    # ---------------- 4. runtime ----------------------------------------------------------
    out("\n" + "=" * 70 + "\n4. RUNTIME (wall clock per instance, seconds; CPU statevector SIMULATION for the quantum rows)\n" + "=" * 70)
    def secs(r, key):
        if key in ("exact_cvrp", "ortools_fast", "ortools_gls"):
            return r.get(key, {}).get("s")
        t = r["totals"].get(key)
        return None if t is None else t["s"]
    out(f"{'method':42s} {'median s':>11s} {'mean s':>11s}")
    for key, label in methods:
        v = [secs(r, key) for r in recs if secs(r, key) is not None]
        if v:
            out(f"{label:42s} {np.median(v):11.4f} {np.mean(v):11.4f}")
    qs = [tr[m]["train_s"] for r in recs for tr in r["trip_results"] for m in ("std", "ansatz")
          if not tr[m].get("trivial")]
    out(f"\nmedian circuit TRAINING time per trip: {np.median(qs):.2f} s "
        f"(the classical exact search for the same trip takes microseconds)")
    out("Simulation cost grows as 2^(k^2): statevector memory = 16 * 2^(k^2) bytes -> "
        + ", ".join(f"k={k}: {16*2**(k*k)/2**20:.3g} MiB" for k in (3, 4, 5)) + ", k=6: 1 TiB.")

    # ---------------- files -----------------------------------------------------------------
    with open(f"main_{a.bins}bins{a.tag}_instances.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ms[0].keys()))
        w.writeheader()
        w.writerows(ms)
    with open(f"analysis_main_{a.bins}bins{a.tag}.txt", "w") as f:
        f.write("\n".join(LINES))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # NQComp / IEEE figure rules: 8 pt Times-style labels, words (not symbols) on axes, units in parentheses
        plt.rcParams.update({"font.family": "serif",
                             "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "Nimbus Roman", "DejaVu Serif"],
                             "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                             "legend.fontsize": 8, "axes.titlesize": 8})
        fig, ax = plt.subplots(1, 2, figsize=(3.5, 2.3))
        for i, (ks, ka, ylab) in enumerate([("feas_std", "feas_ans", "Valid route\nprobability (percent)"),
                                            ("popt_std", "popt_ans", "Optimal route\nprobability (percent)")]):
            for s_, a_ in zip(col(ks), col(ka)):
                ax[i].plot([0, 1], [s_, a_], color="gray", alpha=0.5, marker="o", ms=2, lw=0.6)
            ax[i].plot([0, 1], [np.mean(col(ks)), np.mean(col(ka))], color="red", lw=1.6, marker="o", ms=4, label="Mean over instances")
            bs, ba = np.mean(col("base_" + ks)), np.mean(col("base_" + ka))
            ax[i].plot([0], [bs], "bx", ms=6, label="Random sampling of own search space")
            ax[i].plot([1], [ba], "bx", ms=6)
            ax[i].set_xticks([0, 1]); ax[i].set_xticklabels(["Standard\nQAOA", "QAOAnsatz"])
            ax[i].set_xlim(-0.35, 1.35); ax[i].set_ylabel(ylab)
        h, l = ax[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=1, frameon=False)
        plt.tight_layout(rect=[0, 0.14, 1, 1])
        plt.savefig(f"fig_paired_{a.bins}bins{a.tag}.png", dpi=300); plt.close()

        short = {"exact_cvrp": "Exact CVRP", "ortools_fast": "OR-Tools, fast", "ortools_gls": "OR-Tools, GLS",
                 "exact": "Sweep + exact trips", "nn": "Sweep + nearest neighbor", "sb": "Sweep + SB",
                 "std": "Sweep + standard QAOA", "ansatz": "Sweep + QAOAnsatz"}
        keys = [(k, short[k]) for k, l in methods if any(secs(r, k) is not None for r in recs)]
        med = [np.median([secs(r, k) for r in recs if secs(r, k) is not None]) for k, _ in keys]
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        ax.barh([l for _, l in keys], med, color="steelblue")
        ax.set_xscale("log"); ax.set_xlabel("Median time per instance (seconds, logarithmic scale)")
        ax.invert_yaxis()
        plt.tight_layout(); plt.savefig(f"fig_runtime_{a.bins}bins{a.tag}.png", dpi=300); plt.close()
    except Exception as e:
        out(f"(figures skipped: {e})")
    print(f"\nSaved analysis_main_{a.bins}bins{a.tag}.txt, main_{a.bins}bins{a.tag}_instances.csv and figures.")


if __name__ == "__main__":
    main()

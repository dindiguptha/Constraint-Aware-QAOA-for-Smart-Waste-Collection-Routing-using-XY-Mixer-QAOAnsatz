"""
rev_analyze_ablation.py  --  summarise rev_run_ablation.py (paired by instance).

    python rev_analyze_ablation.py
Prints a table per configuration (depth x init x optimiser) and writes ablation_table.csv.
Question answered: does the QAOAnsatz-vs-standard feasibility advantage survive other
depths / initialisations / optimisers, and does either circuit beat random sampling?
"""
import csv
import json
import numpy as np
from scipy import stats

import rev_config as cfg

rows = [json.loads(l) for l in open("results_ablation.jsonl") if l.strip()]
cfgs = sorted({(r["p"], r["init"], r["optimizer"]) for r in rows},
              key=lambda c: (c[2], c[1], c[0]))
seeds = sorted({r["inst_seed"] for r in rows})
get = {(r["inst_seed"], r["p"], r["init"], r["optimizer"], r["method"]): r for r in rows}

LINES = []
def out(s=""):
    print(s); LINES.append(s)

out(f"ABLATION: {len(seeds)} four-bin instances, exact sampling probabilities, paired by instance")
out("feasibility = DECODED (paper definition). Random-sampling baselines in each circuit's own space:")
out("  Std QAOA: feas 2.34% (strict 0.037%), P(opt) 0.195%;   QAOAnsatz: feas 9.375%, P(opt) 0.78%")
out("NOTE: QAOAnsatz starts in a basis state, so its first cost layer is only a global phase;")
out("      at p=1 the output distribution depends on the mixer angle alone.\n")
hdr = (f"{'optimiser':9s} {'init':6s} {'p':>2s} | {'Std feas%':>9s} {'Ans feas%':>9s} {'ratio':>6s} {'Wilcoxon p':>11s} | "
       f"{'Std Popt%':>9s} {'Ans Popt%':>9s} {'Ans/base':>8s} {'Std/rand':>8s}")
out(hdr)
out("-" * len(hdr))
table = []
for (p, init, opt) in cfgs:
    sf, af, so, ao, ss = [], [], [], [], []
    for s in seeds:
        a = get.get((s, p, init, opt, "std"))
        b = get.get((s, p, init, opt, "ansatz"))
        if a and b:
            sf.append(a["p_feas_dec"]); af.append(b["p_feas_dec"])
            so.append(a["p_opt_dec"]); ao.append(b["p_opt_dec"])
            ss.append(a["p_feas"])
    if not sf:
        continue
    sf, af, so, ao, ss = map(np.array, (sf, af, so, ao, ss))
    try:
        pw = stats.wilcoxon(af, sf).pvalue
    except ValueError:
        pw = float("nan")
    ratio = af.mean() / sf.mean() if sf.mean() > 0 else float("nan")
    enrich = ao.mean() / 0.78125   # random sampling inside the QAOAnsatz space
    out(f"{opt:9s} {init:6s} {p:2d} | {sf.mean():9.3f} {af.mean():9.3f} {ratio:6.1f} {pw:11.2e} | "
        f"{so.mean():9.4f} {ao.mean():9.4f} {enrich:8.2f}x {sf.mean()/2.34375:7.2f}x   (n={len(sf)})")
    table.append({"optimizer": opt, "init": init, "p": p, "n": len(sf),
                  "std_feas": sf.mean(), "ans_feas": af.mean(), "ratio": ratio, "wilcoxon_p": pw,
                  "std_popt": so.mean(), "ans_popt": ao.mean(), "ans_popt_over_random": enrich, "std_feas_over_random": sf.mean() / 2.34375, "std_strict_feas": ss.mean()})

out("\nreading guide: 'ratio' = QAOAnsatz feasibility / Std QAOA feasibility; 'Ans/base' = QAOAnsatz P(optimal)")
out("divided by the P(optimal) of random sampling inside its own space (1.0x = no better than random);")
out("'Std/rand' = Std QAOA decoded feasibility / the 2.34% a uniformly random bitstring already gets.")
if table:
    with open("ablation_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader(); w.writerows(table)
    open("analysis_ablation.txt", "w").write("\n".join(LINES))
    print("\nSaved ablation_table.csv and analysis_ablation.txt")

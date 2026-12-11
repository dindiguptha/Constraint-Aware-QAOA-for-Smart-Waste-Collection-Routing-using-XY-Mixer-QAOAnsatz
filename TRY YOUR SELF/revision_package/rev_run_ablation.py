"""
rev_run_ablation.py  --  Reviewer 4: "only 2 layers, fixed optimiser, fixed initialisation".

Single 4-bin trips (16 qubits). Grid: depth p x initialisation x optimiser x {Std QAOA, QAOAnsatz},
on N_INSTANCES_ABLATION different instances (same instances for every configuration, so the
comparison is paired). Results append to results_ablation.jsonl and the run RESUMES if interrupted.

    python rev_run_ablation.py --n 2 --steps 5     # quick timing test
    python rev_run_ablation.py                      # full grid
Grid size = N * len(ABL_LAYERS) * len(ABL_INITS) * len(ABL_OPTIMIZERS) * 2 circuit trainings.
"""
import argparse
import itertools
import json
import os
import time
import numpy as np

import rev_config as cfg
from rev_instance import generate_instance
import rev_trip_solvers as ts


def _np(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(type(o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=cfg.N_INSTANCES_ABLATION)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", default="results_ablation.jsonl")
    a = ap.parse_args()

    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for line in f:
                r = json.loads(line)
                done.add(r["key"])
    grid = list(itertools.product(cfg.ABL_LAYERS, cfg.ABL_INITS, cfg.ABL_OPTIMIZERS, ("std", "ansatz")))
    total = a.n * len(grid)
    print(f"ablation: {a.n} instances x {len(grid)} configs = {total} trainings ({len(done)} already done)")
    t_start, ran = time.time(), 0
    for i in range(a.n):
        seed = cfg.BASE_SEED + 1000 + i
        D = generate_instance(4, seed)["D"]
        for (p, init, opt, method) in grid:
            key = f"{seed}|{p}|{init}|{opt}|{method}"
            if key in done:
                continue
            r = ts.trip_quantum(D, 4, method, p=p, init=init, optimizer=opt,
                                seed=seed * 10 + p, steps=a.steps)
            r.pop("best_route", None)
            r["key"], r["inst_seed"] = key, seed
            with open(a.out, "a") as f:
                f.write(json.dumps(r, default=_np) + "\n")
            ran += 1
            el = (time.time() - t_start) / ran
            left = (total - len(done) - ran) * el / 60
            print(f"inst {i+1}/{a.n} p={p} {init:6s} {opt:6s} {method:6s} "
                  f"feas={r['p_feas']:.2f}% popt={r['p_opt']:.3f}% ({r['train_s']:.0f}s)  ETA {left:.0f} min",
                  flush=True)
    print("done.")


if __name__ == "__main__":
    main()

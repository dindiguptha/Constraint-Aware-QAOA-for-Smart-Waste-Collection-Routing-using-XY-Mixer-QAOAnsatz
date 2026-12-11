# constraint-aware-qaoa-waste-routing

**Constraint-Aware QAOA for Smart Waste Collection Routing using XY-Mixer QAOAnsatz**
Companion code and data for the NQComp 2027 paper (Paper ID 708, camera-ready version).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dindiguptha/constraint-aware-qaoa-waste-routing/blob/main/run_on_colab_or_kaggle.ipynb)

## What is in this repository

The repository holds two generations of code. Keep **all `.py` files in one folder**: the `rev_*.py` files import the `stage*.py` files.

| | Camera-ready study (this paper) | Original submission (v1, archived) |
|---|---|---|
| Files | `rev_*.py` (plus the `stage*.py` files they import) | `stage*.py` scripts |
| Problem | Capacity-binding CVRP: 150 kg truck, 30-40 kg bins, 8 and 12 bins, several trips; one circuit per trip of at most four bins (16 qubits) | One depot and four bins (TSP-like), plus a k-means 8-bin demo |
| Statistics | Exact sampling probabilities, paired instance-level tests on 30 instances per size | Pooled shot batches (superseded; withdrawn in the camera-ready paper) |
| Results | `results/` | `stage11_raw_results.json` |

## Main findings (see the paper)

- XY-mixer QAOAnsatz returns a valid route in 19.3% (8 bins) and 21.0% (12 bins) of samples, against 2.5% and 2.6% for standard QAOA, and is higher in all 60 instances (paired Wilcoxon p = 1.9e-9).
- Standard QAOA is within 6% of random bitstring sampling. QAOAnsatz is feasible about 2x as often as random sampling inside its own search space.
- The strongest classical baselines (exact trip ordering, OR-Tools with guided local search, Simulated Bifurcation) are better and orders of magnitude faster in simulation. **No quantum advantage is claimed.**

## Quick start

### A. Google Colab or Kaggle (nothing to install)

Open `run_on_colab_or_kaggle.ipynb` (Colab button above). It installs the packages, runs the self-check, starts the three experiments, analyzes them and packs the results (about 1 to 1.5 hours on two cores).
Kaggle: right sidebar, Settings, Internet **On** (needs a verified phone number), then File, Import notebook, and upload the `.ipynb`. Use Save Version, Save & Run All to run in the background.
On Colab the notebook also keeps copies of the results on your Google Drive, so a disconnect cannot lose them.

### B. Local machine

```
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python rev_smoke_test.py                                # 1-2 min; every line must say PASS
```

## Reproducing the paper

| Paper item | Command | Output |
|---|---|---|
| Tables I-III, Fig. 2 (8 bins) | `python rev_run_main.py --bins 8 --trip-order shuffled` then `python rev_analyze_main.py --bins 8 --tag _shuffled` | `analysis_main_8bins_shuffled.txt`, `main_8bins_shuffled_instances.csv`, `fig_paired_8bins_shuffled.png`, `fig_runtime_8bins_shuffled.png` |
| Tables I-III (12 bins) | same with `--bins 12` | `analysis_main_12bins_shuffled.txt`, ... |
| Table IV and per-trip statistics | `python rev_extra_stats.py --tag _shuffled` | printed (shipped in `results/camera_ready/analysis_extra_stats.txt`) |
| Table V (depth, start, optimizer) | `python rev_run_ablation.py` then `python rev_analyze_ablation.py` | `analysis_ablation.txt`, `ablation_table.csv` |
| Table VI (resource scaling) | `PYTHONPATH=. python scaling_measurement/scaling_theory.py` and `PYTHONPATH=. python scaling_measurement/scaling_measure.py 4 ansatz` (the 5-bin run needs about 4 GB of RAM and about 5 minutes) | printed |
| Fig. 1 (instance) | `python rev_make_instance_figure.py --bins 8 --seed 5000 --out fig_instance_8bins.png` | `fig_instance_8bins.png` (the paper's figure has hand-placed demand labels) |
| Replication check of two runs | `python rev_compare_runs.py results/camera_ready results/replication_kaggle` | printed (shipped in `results/replication_kaggle/comparison_with_camera_ready.txt`) |
| Warm-start variant (sweep order) | `python rev_run_main.py --bins 8 --trip-order sweep`, analyze with `--tag ""` | `results/warm_start_sweep_order/` |

The notebook runs the main study, the ablation, the extra statistics, Fig. 1 and the theory part of Table VI. Three items need a separate command (they are already shipped in `results/`, so you only run them to reproduce them): the measured step times of Table VI (`scaling_measure.py`), the warm-start variant (`--trip-order sweep`, 30 and 45 min) and the comparison of two runs (`rev_compare_runs.py`, which needs two complete runs).

The scripts write to the current folder and **resume** after an interruption (finished instances are skipped). To re-analyze the shipped results without rerunning:

```
cp results/camera_ready/*.jsonl .
python rev_analyze_main.py --bins 8  --tag _shuffled
python rev_analyze_main.py --bins 12 --tag _shuffled
python rev_analyze_ablation.py
```

Single-core run times: 8 bins about 30 min, 12 bins about 45 min, ablation about 1 hour. The times reported in the paper were measured on a shared two-core cloud CPU with the three experiments running at once, so they are approximate.

## How the pipeline works

1. `rev_instance.py` generates an instance (seeded): depot at the center of a 10 x 10 area, sensor-derived demands of 30-40 kg, and a simulated congestion factor of 1-2 for every pair of nodes.
2. A classical sweep splits the bins into capacity-feasible trips of at most four bins (capacity is enforced classically, not inside the circuit).
3. `rev_trip_solvers.py` solves every trip with exact search, nearest neighbor, Simulated Bifurcation, standard QAOA and QAOAnsatz. For a trip of up to four bins (16 qubits) it computes the exact sampling probabilities of the trained circuit, so feasibility and optimality have no shot noise.
4. `rev_classical.py` provides the global references: an exact CVRP solver and OR-Tools.
5. `rev_analyze_main.py` runs paired instance-level tests (t-test, Wilcoxon, bootstrap, sign test).

`TRIP_ORDER` in `rev_config.py` controls the order of each trip's bins. QAOAnsatz starts from the identity permutation, so `shuffled` (default) gives a start state with no information, and `sweep` gives a warm start from the classical route. Every setting (capacity, sensor range, congestion, depth, optimizer, instance counts) lives in `rev_config.py`.

## Reproducibility notes

- Seeds: instances use seeds 5000-5029 (main study) and 6000-6009 (ablation). Circuit results are deterministic given the seeds and library versions.
- Two complete, independent runs (Google Colab and Kaggle, different machines and Python versions) give **identical** results: the same circuit probabilities, the same Simulated Bifurcation outputs (including the one failed trip) and the same exact solutions (`results/replication_kaggle/comparison_with_camera_ready.txt`). Simulated Bifurcation uses PyTorch's default random generator without an explicit seed, so a run started from scratch in the same order is reproducible, but a resumed or reordered run may draw different initial conditions.
- Only timings and OR-Tools guided local search differ between the two runs. That search stops after 1 s, so it depends on machine speed: it differed on one of 30 twelve-bin instances (seed 5001), which moves the mean 12-bin gap from 1.56% (Colab, used in the paper) to 1.60% (Kaggle). OR-Tools results can also vary slightly with the version.
- Memory: one circuit of four bins (16 qubits) needs about 1 MiB; five bins (25 qubits) needs about 3.8 GiB at peak and about 217 s per optimizer step; six bins (36 qubits) needs 1 TiB and is not possible on standard hardware.
- The paper's tables come from `results/camera_ready/` (Colab run). `results/replication_kaggle/` is the independent re-run, and `results/warm_start_sweep_order/` is the earlier sweep-order run (QAOAnsatz warm start).

## Repository layout

```
rev_*.py                      camera-ready study (config, instances, solvers, runners, analysis, smoke test)
stage*.py                     original pipeline stages (imported by rev_*.py) and the archived v1 scripts
run_on_colab_or_kaggle.ipynb  one-click notebook
requirements.txt
scaling_measurement/          theory counts and measured step times (Table VI)
results/camera_ready/         raw results (.jsonl), analysis reports, tables (.csv) and figures (used in the paper)
results/replication_kaggle/   independent re-run of the same study on Kaggle, plus the comparison report
results/warm_start_sweep_order/   warm-start variant
```

## Original submission (v1): archived stage scripts

Run in order; each stage imports from earlier ones. **The statistics produced by `stage8` to `stage12` (pooled shot batches, p < 1e-29) are superseded by the instance-level analysis above.**

- `stage1_setup.py`: problem instance (depot + 4 bins), distance matrix (v1 instances; the camera-ready study uses `rev_instance.py`)
- `stage2_baselines.py`: nearest-neighbor heuristic and exact brute-force solver
- `stage3_qubo.py`: one-hot QUBO (PyQUBO), validated with simulated annealing
- `stage3b_sim_bifurcation.py`: Simulated Bifurcation on the same QUBO
- `stage4a_qubo_to_ising.py`: QUBO to Ising conversion, validated against a known energy
- `stage4b_qaoa.py`: standard QAOA in PennyLane (penalty constraints)
- `stage4c_feasibility.py`: feasibility analysis of standard QAOA
- `stage5_qaoansatz.py`: QAOAnsatz with the XY mixer (structural constraint)
- `stage6_log_encoding.py`: binary (logarithmic) position encoding. It uses `compile(strength=500.0)`: PyQUBO's default strength of 5 is too weak against the penalty weights, which lets a solver violate auxiliary constraints and report spuriously low energies for infeasible routes. Do not remove this parameter.
- `stage7_final_comparison.py`: single-run comparison of five methods
- `stage8_multi_trial.py`, `stage9_clustering.py`, `stage10_multi_instance.py`, `stage11_full_study.py`, `stage12_significance.py`: the v1 multi-trial, k-means clustering, multi-instance and pooled-significance experiments (original submission)

Note on the feasibility definition: the original decoders (`decode_solution` in `stage3_qubo.py`) take the last bin set in each position, which is lenient for standard QAOA. The camera-ready analysis reports this "decoded" feasibility next to a strict one (the bitstring is a permutation matrix) and next to random-sampling baselines.

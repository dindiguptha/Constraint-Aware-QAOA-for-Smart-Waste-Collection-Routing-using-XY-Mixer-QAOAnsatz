# Results

| Folder | What it is |
|---|---|
| `camera_ready/` | The run behind the paper's tables and figures (Google Colab, two shared cores). |
| `replication_kaggle/` | The same study run again on Kaggle. Circuit probabilities, Simulated Bifurcation and exact solutions are identical; only timings and one time-limited OR-Tools result differ (see `comparison_with_camera_ready.txt`). |
| `warm_start_sweep_order/` | Earlier run in which each trip's bins were listed in sweep order, so QAOAnsatz started from the classical route (a warm start). Not the main result of the paper. |

Each folder holds the raw results (`*.jsonl`, one line per instance or training run), the analysis reports (`analysis_*.txt`), per-instance tables (`*.csv`) and figures. Reproduce the reports with `rev_analyze_main.py`, `rev_analyze_ablation.py` and `rev_extra_stats.py` (see the main README).

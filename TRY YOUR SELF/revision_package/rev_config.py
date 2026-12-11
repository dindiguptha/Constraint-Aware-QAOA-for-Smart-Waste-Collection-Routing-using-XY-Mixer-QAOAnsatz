"""
rev_config.py  --  ONE place for every setting of the revision experiments.

Change a number here and every script follows. Nothing else is hard-coded.
"""
import numpy as np

# ------------------------------------------------------------------
# Capacity model (answers Reviewer 2: "capacity is never binding")
# ------------------------------------------------------------------
BIN_CAPACITY_KG   = 50      # physical size of one smart bin
TRUCK_CAPACITY_KG = 150     # truck load limit per trip (truck returns to depot to unload)
# IoT sensor model: a bin is collected only when its sensor reads between
# these fill levels. Demand = fill fraction * BIN_CAPACITY_KG.
#   0.60-0.80  -> 30-40 kg  -> a trip holds 3 or 4 bins (default)
#   0.80-1.00  -> 40-50 kg  -> a trip holds exactly 3 bins (9 qubits)
FILL_RANGE        = (0.60, 0.80)
MAX_TRIP_BINS     = 4       # simulation ceiling: 4 bins = 16 qubits (statevector limit)
MIN_QUANTUM_TRIP  = 3       # trips with fewer bins are solved by enumeration (trivial)
# Order in which a trip's bins are handed to the circuits. QAOAnsatz STARTS from the identity
# permutation (bin 1 first, bin 2 second, ...). With "sweep" that start is the classical angular
# route, which is already optimal in ~38% of trips -> an informative warm start. With "shuffled"
# the order is random, so the start state carries no information (the fair reliability test).
TRIP_ORDER        = "shuffled"   # "shuffled" (default, fair) or "sweep" (warm start)

# ------------------------------------------------------------------
# Geometry and (simulated) traffic
# ------------------------------------------------------------------
AREA_SIZE   = 10.0
DEPOT_POS   = (5.0, 5.0)    # depot at the centre so an angular sweep makes sense
USE_TRAFFIC = True          # False -> pure Euclidean distance
TRAFFIC_FACTOR_RANGE = (1.0, 2.0)   # each road segment is 1x-2x slower (simulated congestion)

# ------------------------------------------------------------------
# Quantum circuit settings (paper defaults)
# ------------------------------------------------------------------
LAYERS         = 2          # QAOA depth p
STEPS          = 60         # Adam steps
LEARNING_RATE  = 0.1
INIT           = "fixed"    # "fixed" (all angles 0.5, as in the paper) or "random"
FIXED_INIT_VALUE   = 0.5
RANDOM_INIT_RANGE  = (0.0, np.pi)
OPTIMIZER      = "adam"     # "adam" or "cobyla"
COBYLA_MAXITER = 150
SHOTS          = 500        # shots for the "best route found" sample (paper value)
PENALTY_A      = 10.0       # one-hot penalty weight of the standard-QAOA QUBO (stage3 default)
PENALTY_B_COL  = 8.0        # column penalty of the QAOAnsatz QUBO (stage5 default)

# ------------------------------------------------------------------
# Experiment sizes
# ------------------------------------------------------------------
N_INSTANCES_MAIN = {8: 30, 12: 30}   # global instances per bin count
BASE_SEED        = 5000              # instance seeds are BASE_SEED + index
EXACT_MAX_BINS   = 12                # exact CVRP (subset DP) is run up to this many bins
OR_TOOLS_GLS_SECONDS = 1             # time limit of the OR-Tools metaheuristic run

# Ablation (depth / initialisation / optimiser) on single 4-bin TSP instances
N_INSTANCES_ABLATION = 10
ABL_LAYERS     = [1, 2, 3]
ABL_INITS      = ["fixed", "random"]
ABL_OPTIMIZERS = ["adam", "cobyla"]

COST_TOL = 1e-9   # two route costs closer than this count as "the same cost"

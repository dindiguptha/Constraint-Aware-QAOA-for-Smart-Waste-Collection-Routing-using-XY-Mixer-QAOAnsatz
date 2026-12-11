"""
rev_trip_solvers.py  --  solve ONE trip (3-4 bins) with every method.

Re-uses your validated stage code unchanged:
    stage2_baselines     route_cost, exact_solver, nearest_neighbor
    stage3_qubo          build_qubo, decode_solution          (standard-QAOA QUBO)
    stage4a_qubo_to_ising qubo_to_ising
    stage4b_qaoa         build_hamiltonians                   (cost + X-mixer Hamiltonians)
    stage5_qaoansatz     build_cost_only_qubo, build_var_to_wire,
                         initial_feasible_permutation         (XY-mixer QAOAnsatz)
    stage3b_sim_bifurcation run_simulated_bifurcation

What is NEW here (all driven by rev_config.py):
    * depth p, initialisation (fixed/random), optimiser (adam/cobyla) are arguments
    * sampling probabilities are computed EXACTLY (16 qubits = 65,536 amplitudes), so
      feasibility and P(optimal route) have no shot noise. This removes the need to treat
      repeated shot batches as separate observations (Reviewer 4).
    * a SHOTS-sized sample is still drawn from the exact distribution to report the
      "best route found", as in the paper.
    * analytic random-sampling baselines for each circuit's search space.

Convention (same as the original code): trip-local node 0 = depot, bins 1..k.
"""
import itertools
import math
import time
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

import rev_config as cfg
from stage2_baselines import route_cost, exact_solver, nearest_neighbor
from stage3_qubo import build_qubo, decode_solution
from stage4a_qubo_to_ising import qubo_to_ising
from stage4b_qaoa import build_hamiltonians
from stage5_qaoansatz import (build_cost_only_qubo, build_var_to_wire,
                              initial_feasible_permutation)


# ---------------------------------------------------------------- classical trip solvers
def trip_exact(D_sub, k):
    route, cost = exact_solver(D_sub, k)
    return route, float(cost)


def trip_nn(D_sub, k):
    route = nearest_neighbor(D_sub, k)
    return route, float(route_cost(route, D_sub))


SB_ERROR = None


def sb_available():
    """True if torch, simulated_bifurcation AND your stage3b module all import. If not, the exact
    reason is stored in SB_ERROR and printed by rev_run_main.py."""
    global SB_ERROR
    try:
        import torch  # noqa: F401
        import simulated_bifurcation  # noqa: F401
        import stage3b_sim_bifurcation  # noqa: F401
        return True
    except Exception as e:
        SB_ERROR = f"{type(e).__name__}: {e}"
        return False


def trip_sb(D_sub, k):
    """Simulated Bifurcation on the one-hot QUBO. Returns (route, cost) or (None, None)
    if the sample is not a valid route."""
    from stage3b_sim_bifurcation import run_simulated_bifurcation
    _, qubo, _ = build_qubo(D_sub, k, A=cfg.PENALTY_A)
    sample = run_simulated_bifurcation(qubo, k)
    route = decode_solution(sample, k)
    if route is not None and len(set(route[1:-1])) == k:
        return route, float(route_cost(route, D_sub))
    return None, None


# ---------------------------------------------------------------- quantum trip solvers
def feasible_table(D_sub, k, var_to_wire, n_wires):
    """All k! valid routes as (basis-state index, route cost, route).
    Basis-state index convention = PennyLane probs(): wire 0 is the most significant bit.
    perm[p] = bin (0..k-1) visited at position p  <->  variable x[bin][p]  (as in stage3/5)."""
    idxs, costs, routes = [], [], []
    for perm in itertools.permutations(range(k)):
        idx = 0
        for p, i in enumerate(perm):
            w = var_to_wire[f"x[{i}][{p}]"]
            idx |= 1 << (n_wires - 1 - w)
        route = [0] + [i + 1 for i in perm] + [0]
        idxs.append(idx)
        costs.append(route_cost(route, D_sub))
        routes.append(route)
    return np.array(idxs), np.array(costs), routes


def _build_problem(D_sub, k, method):
    n_wires = k * k
    if method == "std":
        _, qubo, qoff = build_qubo(D_sub, k, A=cfg.PENALTY_A)
        h, J, _ = qubo_to_ising(qubo, qoff)
        names = sorted(set(h.keys()) | set(v for pair in J.keys() for v in pair))
        var_to_wire = {nm: i for i, nm in enumerate(names)}
        assert len(var_to_wire) == n_wires, "unexpected number of qubits"
        cost_h, mixer_h = build_hamiltonians(h, J, var_to_wire)
        return n_wires, var_to_wire, cost_h, mixer_h, None
    elif method == "ansatz":
        _, qubo, qoff = build_cost_only_qubo(D_sub, k, B_col=cfg.PENALTY_B_COL)
        h, J, _ = qubo_to_ising(qubo, qoff)
        var_to_wire = build_var_to_wire(k)
        coeffs, obs = [], []
        for var, c in h.items():
            coeffs.append(c)
            obs.append(qml.PauliZ(var_to_wire[var]))
        for (v1, v2), c in J.items():
            coeffs.append(c)
            obs.append(qml.PauliZ(var_to_wire[v1]) @ qml.PauliZ(var_to_wire[v2]))
        cost_h = qml.Hamiltonian(coeffs, obs, grouping_type=None)
        return n_wires, var_to_wire, cost_h, None, initial_feasible_permutation(k)
    raise ValueError(method)


def _initial_params(p, init, rng):
    if init == "fixed":
        return np.full((2, p), cfg.FIXED_INIT_VALUE, dtype=float)
    if init == "random":
        lo, hi = cfg.RANDOM_INIT_RANGE
        return rng.uniform(lo, hi, size=(2, p))
    raise ValueError(init)


def _train(energy, x0, optimizer, steps, lr):
    p = x0.shape[1]
    if optimizer == "adam":
        params = pnp.array(x0, requires_grad=True)
        opt = qml.AdamOptimizer(stepsize=lr)
        for _ in range(steps):
            params, _ = opt.step_and_cost(energy, params)
        return np.array(params, dtype=float)
    if optimizer == "cobyla":
        from scipy.optimize import minimize

        def f(x):
            return float(energy(pnp.array(x.reshape(2, p), requires_grad=False)))
        res = minimize(f, x0.ravel(), method="COBYLA", options={"maxiter": cfg.COBYLA_MAXITER})
        return np.array(res.x, dtype=float).reshape(2, p)
    raise ValueError(optimizer)


def trip_quantum(D_sub, k, method, p=None, init=None, optimizer=None, seed=0,
                 steps=None, lr=None, shots=None, debug=False):
    """Train + analyse one circuit on one trip.
    method: 'std' (standard QAOA, X mixer, penalties) or 'ansatz' (ring-XY mixer QAOAnsatz).
    Returns a dict of exact metrics (percentages) plus the best route from a SHOTS-sized sample."""
    p = cfg.LAYERS if p is None else p
    init = cfg.INIT if init is None else init
    optimizer = cfg.OPTIMIZER if optimizer is None else optimizer
    steps = cfg.STEPS if steps is None else steps
    lr = cfg.LEARNING_RATE if lr is None else lr
    shots = cfg.SHOTS if shots is None else shots

    t_total = time.perf_counter()
    n_wires, var_to_wire, cost_h, mixer_h, init_wires = _build_problem(D_sub, k, method)
    dev = qml.device("lightning.qubit", wires=n_wires)

    def ring_xy_mixer(beta):
        for pos in range(k):
            group = [pos * k + i for i in range(k)]
            for j in range(k):
                qml.IsingXY(beta, wires=[group[j], group[(j + 1) % k]])

    def ansatz_fn(params):
        if method == "std":
            for w in range(n_wires):
                qml.Hadamard(wires=w)
            for layer in range(p):
                qml.qaoa.cost_layer(params[0][layer], cost_h)
                qml.qaoa.mixer_layer(params[1][layer], mixer_h)
        else:
            for w in init_wires:
                qml.PauliX(wires=w)
            for layer in range(p):
                qml.qaoa.cost_layer(params[0][layer], cost_h)
                ring_xy_mixer(params[1][layer])

    @qml.qnode(dev, diff_method="adjoint")
    def energy(params):
        ansatz_fn(params)
        return qml.expval(cost_h)

    @qml.qnode(dev, diff_method=None)
    def probs_fn(params):
        ansatz_fn(params)
        return qml.probs(wires=range(n_wires))

    rng = np.random.default_rng(seed)
    x0 = _initial_params(p, init, rng)
    e_init = float(energy(pnp.array(x0, requires_grad=False)))
    t0 = time.perf_counter()
    final = _train(energy, x0, optimizer, steps, lr)
    train_s = time.perf_counter() - t0
    fin = pnp.array(final, requires_grad=False)
    e_final = float(energy(fin))

    # ---- exact analysis over ALL 2^(k^2) basis states --------------------------------------
    # Two definitions of "feasible" are reported:
    #   STRICT  : the bitstring is a permutation matrix (exactly one bin per position AND each
    #             bin used once) -> it satisfies every QUBO constraint.
    #   DECODED : the paper's definition = what stage3 decode_solution / stage5 decode_bitstring
    #             accept: take the LAST bin set in each position; valid if every position has one
    #             and the chosen bins are all different. For standard QAOA this silently ignores
    #             extra 1s, so it is more lenient than STRICT. (For QAOAnsatz both coincide,
    #             because the XY mixer keeps exactly one 1 per position.)
    idxs, costs, routes = feasible_table(D_sub, k, var_to_wire, n_wires)
    opt_cost = float(costs.min())
    is_opt = costs <= opt_cost + cfg.COST_TOL
    n_opt = int(is_opt.sum())
    N = 2 ** n_wires
    allidx = np.arange(N)
    shifts = n_wires - 1 - np.arange(n_wires)
    bits = ((allidx[:, None] >> shifts) & 1).astype(np.int8)          # column w = wire w
    if method == "std":      # wire = i*k + p  (sorted variable names x[i][p])
        B = bits.reshape(N, k, k)                                     # (state, bin i, position p)
    else:                    # wire = p*k + i
        B = bits.reshape(N, k, k).transpose(0, 2, 1)                  # -> (state, bin i, position p)
    row_ok = (B.sum(1) == 1).all(1)                                   # every position holds exactly one bin
    strict = np.zeros(N, dtype=bool)
    strict[idxs] = True
    any_p = B.any(axis=1)
    chosen = (k - 1) - np.argmax(B[:, ::-1, :], axis=1)               # last (highest-index) bin set per position
    dec_valid = any_p.all(1) & (np.diff(np.sort(chosen, axis=1), axis=1) != 0).all(1)
    dcost = D_sub[0, chosen[:, 0] + 1] + D_sub[chosen[:, -1] + 1, 0]
    for pos in range(k - 1):
        dcost = dcost + D_sub[chosen[:, pos] + 1, chosen[:, pos + 1] + 1]
    dec_opt = dec_valid & (dcost <= opt_cost + cfg.COST_TOL)
    strict_opt = np.zeros(N, dtype=bool)
    strict_opt[idxs[is_opt]] = True

    t1 = time.perf_counter()
    probs = np.array(probs_fn(fin), dtype=float)
    probs = np.clip(probs, 0.0, None)
    probs = probs / probs.sum()
    p_feas, p_opt = float(probs[strict].sum()), float(probs[strict_opt].sum())
    p_feas_dec, p_opt_dec = float(probs[dec_valid].sum()), float(probs[dec_opt].sum())
    p_row_ok = float(probs[row_ok].sum())
    mean_feas_cost = float((probs[dec_valid] * dcost[dec_valid]).sum() / p_feas_dec) if p_feas_dec > 0 else None

    # random-sampling baselines inside each circuit's own search space
    space = np.ones(N, dtype=bool) if method == "std" else row_ok     # 2^(k^2) states  vs  k^k states
    ns = space.sum()
    base = {"base_feas": 100.0 * (strict & space).sum() / ns, "base_opt": 100.0 * (strict_opt & space).sum() / ns,
            "base_feas_dec": 100.0 * (dec_valid & space).sum() / ns, "base_opt_dec": 100.0 * (dec_opt & space).sum() / ns}
    base = {key: float(v) for key, v in base.items()}

    # sample (ideal, noiseless) from the exact distribution -> best route found, as in the paper
    srng = np.random.default_rng(seed + 777)
    sample_idx = srng.choice(N, size=shots, p=probs)
    shot_feas = float(100.0 * strict[sample_idx].sum() / shots)
    shot_feas_dec = float(100.0 * dec_valid[sample_idx].sum() / shots)
    best_cost, best_route, best_cost_strict = None, None, None
    if dec_valid[sample_idx].any():
        sel = sample_idx[dec_valid[sample_idx]]
        j = int(np.argmin(dcost[sel]))
        best_cost = float(dcost[sel][j])
        ch = chosen[sel[j]]
        best_route = [0] + [int(c) + 1 for c in ch] + [0]
    if strict[sample_idx].any():
        pos_of = {int(i): c for i, c in zip(idxs, costs)}
        best_cost_strict = float(min(pos_of[int(i)] for i in sample_idx if strict[i]))
    sample_s = time.perf_counter() - t1

    out = {
        "method": method, "k": k, "p": p, "init": init, "optimizer": optimizer, "seed": seed,
        "p_feas": 100 * p_feas, "p_opt": 100 * p_opt,
        "p_feas_dec": 100 * p_feas_dec, "p_opt_dec": 100 * p_opt_dec, "p_row_ok": 100 * p_row_ok,
        "mean_feasible_cost": mean_feas_cost, "opt_cost": opt_cost, "n_opt_routes": n_opt,
        **base,
        "shot_feas": shot_feas, "shot_feas_dec": shot_feas_dec,
        "best_cost": best_cost, "best_cost_strict": best_cost_strict,
        "best_route": best_route,
        "e_init": e_init, "e_final": e_final,
        "train_s": train_s, "sample_s": sample_s, "total_s": time.perf_counter() - t_total,
    }
    if debug:   # used only by rev_smoke_test.py to cross-check against the original decoders
        out["_probs"] = probs
        out["_var_to_wire"] = var_to_wire
        out["_sample_idx"] = sample_idx
    return out

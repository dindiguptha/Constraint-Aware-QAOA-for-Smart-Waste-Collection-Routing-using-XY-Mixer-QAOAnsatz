import math, json
import numpy as np
import rev_config as cfg
from rev_instance import generate_instance
from stage3_qubo import build_qubo
from stage4a_qubo_to_ising import qubo_to_ising
from stage5_qaoansatz import build_cost_only_qubo

rows = []
for k in (3, 4, 5, 6):
    D = generate_instance(k, 5000)["D"]
    _, q1, o1 = build_qubo(D, k, A=cfg.PENALTY_A)
    h1, J1, _ = qubo_to_ising(q1, o1)
    _, q2, o2 = build_cost_only_qubo(D, k, B_col=cfg.PENALTY_B_COL)
    h2, J2, _ = qubo_to_ising(q2, o2)
    n = k * k
    rows.append({"k": k, "qubits": n, "std_h": len(h1), "std_J": len(J1), "ans_h": len(h2), "ans_J": len(J2),
                 "mem_bytes": 16 * 2 ** n, "full_pairs": n * (n - 1) // 2})
    r = rows[-1]
    # two-qubit rotations per layer: cost layer = one RZZ per J term; ansatz mixer adds k^2 IsingXY gates
    r["std_2q_layer"] = r["std_J"]
    r["ans_2q_layer"] = r["ans_J"] + k * k
    r["ans_2q_p2"] = 2 * r["ans_2q_layer"]
    print(r)
json.dump(rows, open("scaling_theory.json", "w"))

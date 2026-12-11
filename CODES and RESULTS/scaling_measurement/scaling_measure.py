import sys, time, json, numpy as np
import pennylane as qml
from pennylane import numpy as pnp
import rev_config as cfg
import rev_trip_solvers as ts
from rev_instance import generate_instance

k = int(sys.argv[1]); method = sys.argv[2]
D = generate_instance(k, 5000)["D"]
n_wires, var_to_wire, cost_h, mixer_h, init_wires = ts._build_problem(D, k, method)
dev = qml.device("lightning.qubit", wires=n_wires)
p = 2
def ring(beta):
    for pos in range(k):
        g = [pos * k + i for i in range(k)]
        for j in range(k):
            qml.IsingXY(beta, wires=[g[j], g[(j + 1) % k]])
def ansatz(params):
    if method == "std":
        for w in range(n_wires): qml.Hadamard(wires=w)
        for l in range(p):
            qml.qaoa.cost_layer(params[0][l], cost_h); qml.qaoa.mixer_layer(params[1][l], mixer_h)
    else:
        for w in init_wires: qml.PauliX(wires=w)
        for l in range(p):
            qml.qaoa.cost_layer(params[0][l], cost_h); ring(params[1][l])
@qml.qnode(dev, diff_method="adjoint")
def energy(params):
    ansatz(params); return qml.expval(cost_h)
x0 = pnp.array(np.full((2, p), 0.5), requires_grad=True)
t0 = time.perf_counter(); e = float(energy(pnp.array(x0, requires_grad=False))); t_fwd = time.perf_counter() - t0
t0 = time.perf_counter(); opt = qml.AdamOptimizer(0.1); x1, _ = opt.step_and_cost(energy, x0); t_step = time.perf_counter() - t0
import resource
print(json.dumps({"k": k, "method": method, "qubits": n_wires, "t_forward_s": round(t_fwd, 3), "t_adam_step_s": round(t_step, 3),
                  "peak_rss_MiB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}))

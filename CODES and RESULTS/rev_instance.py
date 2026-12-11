"""
rev_instance.py  --  capacity-binding instances + classical sweep split into trips.

Node numbering follows the original pipeline: node 0 = depot, bins are 1..n.
Inside this file "bin index" b = 0..n-1 refers to node b+1.
"""
import itertools
import math
import numpy as np
import rev_config as cfg


def generate_instance(n_bins, seed):
    """Depot + n_bins smart bins.
    demand_i = round(sensor_fill_i * BIN_CAPACITY_KG), sensor_fill ~ U(FILL_RANGE).
    D = travel cost matrix (distance x simulated congestion factor)."""
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0, cfg.AREA_SIZE, size=(n_bins, 2))
    depot = np.array(cfg.DEPOT_POS, dtype=float)
    fill = rng.uniform(cfg.FILL_RANGE[0], cfg.FILL_RANGE[1], size=n_bins)   # IoT readings
    demand = np.round(fill * cfg.BIN_CAPACITY_KG).astype(int)

    pts = np.vstack([depot, coords])
    diff = pts[:, None, :] - pts[None, :, :]
    D_geo = np.sqrt((diff ** 2).sum(-1))
    if cfg.USE_TRAFFIC:
        F = rng.uniform(cfg.TRAFFIC_FACTOR_RANGE[0], cfg.TRAFFIC_FACTOR_RANGE[1],
                        size=(n_bins + 1, n_bins + 1))
        F = np.triu(F, 1)
        F = F + F.T + np.eye(n_bins + 1)      # symmetric, diagonal 1
    else:
        F = np.ones((n_bins + 1, n_bins + 1))
    D = D_geo * F
    return {"seed": seed, "n_bins": n_bins, "coords": coords, "depot": depot,
            "fill": fill, "demand": demand, "D_geo": D_geo, "D": D}


def sub_matrix(D, trip):
    """Distance matrix of one trip: index 0 = depot, 1..k = the trip's bins in the
    order given by `trip` (list of bin indices 0..n-1)."""
    nodes = [0] + [b + 1 for b in trip]
    return D[np.ix_(nodes, nodes)]


def route_cost(route, D):
    return float(sum(D[route[i]][route[i + 1]] for i in range(len(route) - 1)))


def trip_exact_cost(D, trip):
    """Optimal tour cost of a (small) trip by enumeration."""
    Ds = sub_matrix(D, trip)
    k = len(trip)
    if k == 0:
        return 0.0
    best = math.inf
    for perm in itertools.permutations(range(1, k + 1)):
        best = min(best, route_cost([0] + list(perm) + [0], Ds))
    return best


def sweep_partition(inst):
    """Classical sweep: sort bins by polar angle around the depot, then fill trips in
    that order until the truck capacity (or MAX_TRIP_BINS) would be exceeded.
    All starting angles are tried; fewest trips wins, ties broken by total exact trip cost.
    Returns a list of trips, each a list of bin indices."""
    n = inst["n_bins"]
    dem = inst["demand"]
    ang = np.arctan2(inst["coords"][:, 1] - inst["depot"][1],
                     inst["coords"][:, 0] - inst["depot"][0])
    order = list(np.argsort(ang))
    best = None
    for s in range(n):
        seq = order[s:] + order[:s]
        trips, cur, load = [], [], 0
        for b in seq:
            if cur and (load + dem[b] > cfg.TRUCK_CAPACITY_KG or len(cur) >= cfg.MAX_TRIP_BINS):
                trips.append(cur)
                cur, load = [], 0
            cur.append(int(b))
            load += int(dem[b])
        if cur:
            trips.append(cur)
        key = (len(trips), sum(trip_exact_cost(inst["D"], t) for t in trips))
        if best is None or key < best[0]:
            best = (key, trips)
    return best[1]


if __name__ == "__main__":
    inst = generate_instance(8, cfg.BASE_SEED)
    print("demand (kg):", inst["demand"], " total:", inst["demand"].sum())
    trips = sweep_partition(inst)
    for t in trips:
        print("trip", t, "load", int(inst["demand"][t].sum()), "kg")

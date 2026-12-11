"""
rev_classical.py  --  classical reference solvers for the WHOLE capacity problem.

  exact_cvrp : exact optimum by dynamic programming over subsets (Held-Karp for every
               subset + optimal partition into trips). Practical up to ~12-14 bins.
  ortools_cvrp : Google OR-Tools routing solver (the established classical tool).

Both use the same rules as the quantum pipeline: truck capacity TRUCK_CAPACITY_KG and
at most MAX_TRIP_BINS bins per trip.
"""
import math
import time
import rev_config as cfg


def exact_cvrp(D, demand, cap=None, max_stops=None):
    """Returns (best_cost, trips) with trips = list of lists of bin indices (0..n-1)."""
    cap = cfg.TRUCK_CAPACITY_KG if cap is None else cap
    max_stops = cfg.MAX_TRIP_BINS if max_stops is None else max_stops
    n = len(demand)
    INF = math.inf
    size_all = 1 << n
    dp = [[INF] * n for _ in range(size_all)]
    for i in range(n):
        if demand[i] <= cap:
            dp[1 << i][i] = D[0][i + 1]
    load = [0] * size_all
    size = [0] * size_all
    tsp = [INF] * size_all

    for mask in range(1, size_all):
        low = mask & -mask
        i0 = low.bit_length() - 1
        load[mask] = load[mask ^ low] + int(demand[i0])
        size[mask] = size[mask ^ low] + 1
        if load[mask] > cap or size[mask] > max_stops:
            continue
        row = dp[mask]
        best_close = INF
        for last in range(n):
            if not (mask >> last) & 1:
                continue
            c = row[last]
            if c == INF:
                continue
            close = c + D[last + 1][0]
            if close < best_close:
                best_close = close
            if size[mask] < max_stops:
                for nxt in range(n):
                    if (mask >> nxt) & 1:
                        continue
                    if load[mask] + int(demand[nxt]) > cap:
                        continue
                    nm = mask | (1 << nxt)
                    v = c + D[last + 1][nxt + 1]
                    if v < dp[nm][nxt]:
                        dp[nm][nxt] = v
        tsp[mask] = best_close

    best = [INF] * size_all
    choice = [0] * size_all
    best[0] = 0.0
    for mask in range(1, size_all):
        low = mask & -mask
        sub = mask
        while sub:
            if (sub & low) and tsp[sub] < INF:
                cand = best[mask ^ sub] + tsp[sub]
                if cand < best[mask]:
                    best[mask] = cand
                    choice[mask] = sub
            sub = (sub - 1) & mask
    full = size_all - 1
    trips, m = [], full
    while m:
        sub = choice[m]
        trips.append([i for i in range(n) if (sub >> i) & 1])
        m ^= sub
    return best[full], trips


def ortools_cvrp(D, demand, mode="fast", cap=None, max_stops=None, gls_seconds=None):
    """OR-Tools CVRP. mode='fast': greedy first solution + plain local search (no time limit).
    mode='gls': guided local search for gls_seconds. Returns (cost, trips, seconds) or None
    if OR-Tools is not installed / no solution."""
    try:
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    except ImportError:
        return None
    cap = cfg.TRUCK_CAPACITY_KG if cap is None else cap
    max_stops = cfg.MAX_TRIP_BINS if max_stops is None else max_stops
    gls_seconds = cfg.OR_TOOLS_GLS_SECONDS if gls_seconds is None else gls_seconds
    n = len(demand)
    SCALE = 10000
    t0 = time.perf_counter()
    manager = pywrapcp.RoutingIndexManager(n + 1, n, 0)   # n vehicles = upper bound on trips
    routing = pywrapcp.RoutingModel(manager)

    def dist_cb(i, j):
        return int(round(D[manager.IndexToNode(i)][manager.IndexToNode(j)] * SCALE))
    tcb = routing.RegisterTransitCallback(dist_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(tcb)

    dem = [0] + [int(x) for x in demand]
    dcb = routing.RegisterUnaryTransitCallback(lambda i: dem[manager.IndexToNode(i)])
    routing.AddDimensionWithVehicleCapacity(dcb, 0, [cap] * n, True, "Load")
    cnt = [0] + [1] * n
    ccb = routing.RegisterUnaryTransitCallback(lambda i: cnt[manager.IndexToNode(i)])
    routing.AddDimensionWithVehicleCapacity(ccb, 0, [max_stops] * n, True, "Stops")

    sp = pywrapcp.DefaultRoutingSearchParameters()
    sp.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    if mode == "gls":
        sp.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        sp.time_limit.FromMilliseconds(int(gls_seconds * 1000))
    sol = routing.SolveWithParameters(sp)
    secs = time.perf_counter() - t0
    if sol is None:
        return None
    trips = []
    for v in range(n):
        idx = routing.Start(v)
        trip = []
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            if node != 0:
                trip.append(node - 1)
            idx = sol.Value(routing.NextVar(idx))
        if trip:
            trips.append(trip)
    cost = 0.0
    for t in trips:
        route = [0] + [b + 1 for b in t] + [0]
        cost += sum(D[route[i]][route[i + 1]] for i in range(len(route) - 1))
    return cost, trips, secs


if __name__ == "__main__":
    from rev_instance import generate_instance
    inst = generate_instance(8, cfg.BASE_SEED)
    t0 = time.perf_counter()
    c, tr = exact_cvrp(inst["D"], inst["demand"])
    print("exact", round(c, 4), tr, f"{time.perf_counter()-t0:.2f}s")
    for mode in ("fast", "gls"):
        r = ortools_cvrp(inst["D"], inst["demand"], mode)
        print("ortools", mode, None if r is None else (round(r[0], 4), r[1], round(r[2], 3)))

"""Minimum latency problem (MLP) at census scale, exact rational arithmetic.

Depot is node 0, customers are 1..n.  A tour is a permutation of the
customers; its latency is the sum of arrival times,

    latency = sum_k (n - k + 1) * d(leg k),

where leg 1 leaves the depot (weight n) and leg n arrives at the last
customer (weight 1).  There is no return leg.  This is the
position-dependent (time-dependent TSP) view: an arc's cost depends on
where in the tour it is traversed.

Everything is exact ``Fraction`` arithmetic.  Solvers: brute-force
permutation census (oracle), Held-Karp DP over subsets whose transition
weight depends only on |S| (so the DP is exact for latency, not just
for TSP), heuristics (nearest neighbour, cheapest insertion, 2-opt),
and three lower bounds.  Instance families: Euclidean rational points,
points on a line, two clusters, asymmetric / non-metric random
matrices, and a full census of {1,2}-valued symmetric matrices.
"""

from fractions import Fraction
from itertools import combinations, permutations
import random

F = Fraction


# ---------------------------------------------------------------- tours

def arrivals(dist, tour):
    """Arrival time at each customer, in tour order."""
    out, t, prev = [], F(0), 0
    for v in tour:
        t += dist[prev][v]
        out.append(t)
        prev = v
    return out


def latency(dist, tour, weights=None):
    """Sum of arrival times (optionally priority-weighted)."""
    arr = arrivals(dist, tour)
    if weights is None:
        return sum(arr, F(0))
    return sum((weights[v] * a for v, a in zip(tour, arr)), F(0))


def latency_by_legs(dist, tour):
    """Same latency via leg weights n, n-1, ..., 1 (position view)."""
    n = len(tour)
    total, prev = F(0), 0
    for k, v in enumerate(tour):
        total += (n - k) * dist[prev][v]
        prev = v
    return total


def path_length(dist, tour):
    """Total travelled distance, no return leg (TSP path objective)."""
    total, prev = F(0), 0
    for v in tour:
        total += dist[prev][v]
        prev = v
    return total


def tour_length(dist, tour):
    """Total travelled distance including return to depot (TSP tour)."""
    return path_length(dist, tour) + dist[tour[-1]][0]


# ---------------------------------------------------------------- solvers

def brute_force(dist, objective=latency):
    """Oracle: (best value, list of all optimal tours)."""
    n = len(dist) - 1
    best, tours = None, []
    for tour in permutations(range(1, n + 1)):
        val = objective(dist, tour)
        if best is None or val < best:
            best, tours = val, [tour]
        elif val == best:
            tours.append(tour)
    return best, tours


def held_karp_latency(dist):
    """Exact MLP by DP over subsets.

    DP[S][j] = minimum weighted leg sum of a partial tour visiting
    exactly S and ending at j.  The next leg is leg |S|+1, so its
    weight n-|S| depends only on |S|: the position-dependent cost
    still decomposes over subsets.  Returns (value, tour, n_states).
    """
    n = len(dist) - 1
    # dp[(mask, j)] = (value, predecessor)
    dp = {}
    for j in range(1, n + 1):
        dp[(1 << (j - 1), j)] = (n * dist[0][j], 0)
    for size in range(2, n + 1):
        w = n - size + 1  # weight of leg `size`
        for subset in combinations(range(1, n + 1), size):
            mask = sum(1 << (v - 1) for v in subset)
            for j in subset:
                prev_mask = mask ^ (1 << (j - 1))
                best = None
                for i in subset:
                    if i == j:
                        continue
                    cand = dp[(prev_mask, i)][0] + w * dist[i][j]
                    if best is None or cand < best[0]:
                        best = (cand, i)
                dp[(mask, j)] = best
    full = (1 << n) - 1
    end = min(range(1, n + 1), key=lambda j: dp[(full, j)][0])
    value = dp[(full, end)][0]
    tour, mask, j = [], full, end
    while j != 0:
        tour.append(j)
        _, prev = dp[(mask, j)]
        mask ^= 1 << (j - 1)
        j = prev
    return value, tuple(reversed(tour)), len(dp)


def held_karp_path(dist):
    """Exact TSP path (min total distance, no return) by subset DP."""
    n = len(dist) - 1
    dp = {(1 << (j - 1), j): (dist[0][j], 0) for j in range(1, n + 1)}
    for size in range(2, n + 1):
        for subset in combinations(range(1, n + 1), size):
            mask = sum(1 << (v - 1) for v in subset)
            for j in subset:
                prev_mask = mask ^ (1 << (j - 1))
                dp[(mask, j)] = min(
                    ((dp[(prev_mask, i)][0] + dist[i][j], i)
                     for i in subset if i != j),
                    key=lambda p: p[0])
    full = (1 << n) - 1
    end = min(range(1, n + 1), key=lambda j: dp[(full, j)][0])
    value = dp[(full, end)][0]
    tour, mask, j = [], full, end
    while j != 0:
        tour.append(j)
        _, prev = dp[(mask, j)]
        mask ^= 1 << (j - 1)
        j = prev
    return value, tuple(reversed(tour))


# ---------------------------------------------------------------- heuristics

def nearest_neighbour(dist, start=None):
    """Greedy nearest unvisited customer (ties: smallest index)."""
    n = len(dist) - 1
    unvisited = set(range(1, n + 1))
    tour, prev = [], 0
    if start is not None:
        tour.append(start)
        unvisited.discard(start)
        prev = start
    while unvisited:
        nxt = min(unvisited, key=lambda v: (dist[prev][v], v))
        tour.append(nxt)
        unvisited.discard(nxt)
        prev = nxt
    return tuple(tour)


def cheapest_insertion(dist):
    """Insert customers one at a time (nearest-to-depot first) at the
    position minimising the latency increase."""
    n = len(dist) - 1
    order = sorted(range(1, n + 1), key=lambda v: (dist[0][v], v))
    tour = [order[0]]
    for v in order[1:]:
        best_pos, best_val = None, None
        for pos in range(len(tour) + 1):
            cand = tour[:pos] + [v] + tour[pos:]
            val = latency(dist, cand)
            if best_val is None or val < best_val:
                best_pos, best_val = pos, val
        tour.insert(best_pos, v)
    return tuple(tour)


def two_opt(dist, tour, objective=latency):
    """First-improvement 2-opt (segment reversal) to a local optimum.
    Returns (tour, n_improving_moves).  Note: with asymmetric distances
    reversal also flips arc directions; the objective is recomputed
    exactly, so this stays correct."""
    tour = list(tour)
    best = objective(dist, tour)
    moves = 0
    improved = True
    while improved:
        improved = False
        for i in range(len(tour)):
            for j in range(i + 1, len(tour)):
                cand = tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]
                val = objective(dist, cand)
                if val < best:
                    tour, best, moves = cand, val, moves + 1
                    improved = True
                    break
            if improved:
                break
    return tuple(tour), moves


def or_opt(dist, tour, objective=latency):
    """Relocate single customers to better positions, to local optimum."""
    tour = list(tour)
    best = objective(dist, tour)
    improved = True
    while improved:
        improved = False
        for i in range(len(tour)):
            rest = tour[:i] + tour[i + 1:]
            for pos in range(len(rest) + 1):
                if pos == i:
                    continue
                cand = rest[:pos] + [tour[i]] + rest[pos:]
                val = objective(dist, cand)
                if val < best:
                    tour, best = cand, val
                    improved = True
                    break
            if improved:
                break
    return tuple(tour)


def local_optima(dist, objective=latency):
    """All tours that are 2-opt local optima (census, small n)."""
    n = len(dist) - 1
    out = []
    for tour in permutations(range(1, n + 1)):
        val = objective(dist, tour)
        if all(objective(dist, tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:])
               >= val
               for i in range(n) for j in range(i + 1, n)):
            out.append(tour)
    return out


# ---------------------------------------------------------------- bounds

def lb_direct(dist):
    """Sum of direct depot distances.  Valid under triangle inequality
    (arrival_i >= d(0,i)); may be invalid without it."""
    return sum((dist[0][i] for i in range(1, len(dist))), F(0))


def lb_arcs(dist):
    """Rearrangement bound: the tour uses n arcs with weights n..1;
    pair the largest weights with the smallest available arcs."""
    n = len(dist) - 1
    arcs = sorted(dist[i][j] for i in range(n + 1)
                  for j in range(1, n + 1) if i != j)
    return sum(((n - k) * arcs[k] for k in range(n)), F(0))


def _mst_weight(dist, nodes):
    """Prim MST weight over `nodes` (symmetrised by min direction)."""
    nodes = list(nodes)
    in_tree = {nodes[0]}
    total = F(0)
    while len(in_tree) < len(nodes):
        w, v = min((min(dist[i][j], dist[j][i]), j)
                   for i in in_tree for j in nodes if j not in in_tree)
        total += w
        in_tree.add(v)
    return total


def lb_mst_prefix(dist):
    """Sum over j of min over j-subsets S of MST({0} u S): the arrival
    time of the j-th customer is at least the MST weight of the set
    visited so far (the travelled path spans it)."""
    n = len(dist) - 1
    total = F(0)
    for j in range(1, n + 1):
        total += min(_mst_weight(dist, (0,) + s)
                     for s in combinations(range(1, n + 1), j))
    return total


# ---------------------------------------------------------------- instances

def euclidean(points):
    """Squared-distance-free exact matrix: points are (x, y) Fractions
    on a line y=0 or with Pythagorean distances; caller ensures the
    Euclidean distance is rational.  Here: Manhattan-free helper using
    exact sqrt of perfect squares only."""
    n = len(points)
    dist = [[F(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            dx = points[i][0] - points[j][0]
            dy = points[i][1] - points[j][1]
            sq = dx * dx + dy * dy
            num, den = sq.numerator, sq.denominator
            rn, rd = int(num ** 0.5), int(den ** 0.5)
            if rn * rn != num or rd * rd != den:
                raise ValueError("non-rational Euclidean distance")
            dist[i][j] = F(rn, rd)
    return dist


def manhattan(points):
    n = len(points)
    return [[abs(points[i][0] - points[j][0]) + abs(points[i][1] - points[j][1])
             for j in range(n)] for i in range(n)]


def line_instance(positions):
    """Depot at 0, customers at signed positions on a line."""
    pts = [F(0)] + [F(p) for p in positions]
    return [[abs(a - b) for b in pts] for a in pts]


def random_euclidean_grid(n, seed, grid=10):
    """Random points on an integer grid, Manhattan distance (metric)."""
    rng = random.Random(seed)
    pts = [(F(0), F(0))]
    seen = {(0, 0)}
    while len(pts) < n + 1:
        p = (rng.randrange(grid + 1), rng.randrange(grid + 1))
        if p not in seen:
            seen.add(p)
            pts.append((F(p[0]), F(p[1])))
    return manhattan(pts)


def two_clusters(n_near, n_far, gap, spread=1, seed=0):
    """Near cluster around (1,0), far cluster around (1+gap,0),
    Manhattan distance, depot at origin."""
    rng = random.Random(seed)
    pts = [(F(0), F(0))]
    for cx, count in ((1, n_near), (1 + gap, n_far)):
        for _ in range(count):
            pts.append((F(cx + rng.randrange(spread + 1)),
                        F(rng.randrange(spread + 1))))
    return manhattan(pts)


def random_matrix(n, seed, lo=1, hi=9, symmetric=True, metric=False):
    rng = random.Random(seed)
    dist = [[F(0)] * (n + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(n + 1):
            if i == j:
                continue
            if symmetric and j < i:
                dist[i][j] = dist[j][i]
            else:
                dist[i][j] = F(rng.randint(lo, hi))
    if metric:  # Floyd-Warshall closure
        for k in range(n + 1):
            for i in range(n + 1):
                for j in range(n + 1):
                    if dist[i][k] + dist[k][j] < dist[i][j]:
                        dist[i][j] = dist[i][k] + dist[k][j]
    return dist


def census_binary(n):
    """All symmetric matrices on depot+n customers with off-diagonal
    entries in {1,2}.  Yields dist matrices."""
    pairs = [(i, j) for i in range(n + 1) for j in range(i + 1, n + 1)]
    for bits in range(1 << len(pairs)):
        dist = [[F(0)] * (n + 1) for _ in range(n + 1)]
        for b, (i, j) in enumerate(pairs):
            v = F(2) if (bits >> b) & 1 else F(1)
            dist[i][j] = dist[j][i] = v
        yield dist


def is_metric(dist):
    n = len(dist)
    return all(dist[i][j] <= dist[i][k] + dist[k][j]
               for i in range(n) for j in range(n) for k in range(n))

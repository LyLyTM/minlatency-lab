"""Benchmark tables for minlatency-lab.  Run: python3 -m benchmarks.bench"""
import itertools
import math
import random
import time
from fractions import Fraction as F

from minlatency.core import (
    brute_force, census_binary, cheapest_insertion, held_karp_latency,
    held_karp_path, latency, lb_arcs, lb_direct, lb_mst_prefix,
    line_instance, local_optima, nearest_neighbour, or_opt, path_length,
    random_euclidean_grid, random_matrix, two_clusters, two_opt,
)


def mean(xs):
    return sum(xs, F(0)) / len(xs)


def table1_solver():
    print("== 1. Held-Karp DP (position weights) vs brute force ==")
    checked = 0
    for seed in range(15):
        for sym, met in [(True, True), (True, False), (False, False)]:
            d = random_matrix(7, seed, symmetric=sym, metric=met)
            assert held_karp_latency(d)[0] == brute_force(d)[0]
            checked += 1
    print(f"  exact match on {checked} instances (sym/metric/asym)")
    for n in (5, 8, 10, 12):
        d = random_euclidean_grid(n, 1)
        _, _, states = held_karp_latency(d)
        print(f"  n={n}: DP states {states}, permutations {math.factorial(n)}")


def table2_census_binary():
    print("== 2. Census {1,2} symmetric, n=4 (1024 matrices) ==")
    stats = dict(tsp_diff=0, nn_opt=0, ins_opt=0, stuck=0,
                 lbm_tight=0, lba_tight=0)
    ratios = {}
    max_nn = F(1)
    total = 0
    for d in census_binary(4):
        total += 1
        opt, _ = brute_force(d)
        _, tsp_tours = brute_force(d, path_length)
        if min(latency(d, t) for t in tsp_tours) > opt:
            stats['tsp_diff'] += 1
        nn = nearest_neighbour(d)
        t2, _ = two_opt(d, nn)
        if latency(d, nn) == opt:
            stats['nn_opt'] += 1
        if latency(d, cheapest_insertion(d)) == opt:
            stats['ins_opt'] += 1
        if latency(d, t2) > opt:
            stats['stuck'] += 1
        if lb_mst_prefix(d) == opt:
            stats['lbm_tight'] += 1
        if lb_arcs(d) == opt:
            stats['lba_tight'] += 1
        max_nn = max(max_nn, latency(d, nn) / opt)
        for name, val in [('nn', latency(d, nn)),
                          ('ins', latency(d, cheapest_insertion(d))),
                          ('2opt', latency(d, t2)),
                          ('lb_direct', lb_direct(d)),
                          ('lb_arcs', lb_arcs(d)),
                          ('lb_mst', lb_mst_prefix(d))]:
            ratios.setdefault(name, []).append(val / opt)
    print(f"  TSP-optimal not latency-optimal: {stats['tsp_diff']}/{total}")
    print(f"  NN optimal {stats['nn_opt']}, insertion optimal "
          f"{stats['ins_opt']}, 2-opt(NN) stuck {stats['stuck']}")
    print(f"  LB tight: mst-prefix {stats['lbm_tight']}, "
          f"arcs {stats['lba_tight']}, direct 0")
    print("  mean ratio to opt:",
          {k: round(float(mean(v)), 4) for k, v in ratios.items()})
    print(f"  worst NN ratio {max_nn} = {float(max_nn):.4f}")


def table3_census_ternary():
    print("== 3. Census {1,2,3} symmetric, n=4 (59049 matrices, int) ==")
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    tours = list(itertools.permutations(range(1, 5)))
    total = tsp_diff = nn_opt = 0
    max_tsp = max_nn = F(1)
    sum_tsp = sum_nn = F(0)
    for vals in itertools.product([1, 2, 3], repeat=10):
        d = [[0] * 5 for _ in range(5)]
        for v, (i, j) in zip(vals, pairs):
            d[i][j] = d[j][i] = v
        lat = {t: latency(d, t) for t in tours}
        path = {t: path_length(d, t) for t in tours}
        opt, tspv = min(lat.values()), min(path.values())
        best_lat_tsp = min(lat[t] for t in tours if path[t] == tspv)
        total += 1
        if best_lat_tsp > opt:
            tsp_diff += 1
        nn = nearest_neighbour(d)
        if lat[nn] == opt:
            nn_opt += 1
        sum_tsp += F(best_lat_tsp, opt)
        sum_nn += F(lat[nn], opt)
        max_tsp = max(max_tsp, F(best_lat_tsp, opt))
        max_nn = max(max_nn, F(lat[nn], opt))
    print(f"  TSP/MLP optimal sets disjoint: {tsp_diff}/{total} "
          f"({100 * tsp_diff / total:.2f}%)")
    print(f"  mean latency ratio of best TSP tour {float(sum_tsp/total):.4f},"
          f" worst {max_tsp}")
    print(f"  NN optimal {nn_opt}/{total}, mean ratio "
          f"{float(sum_nn/total):.4f}, worst {max_nn}")


def table4_grid_scaling():
    print("== 4. Random Manhattan grid, heuristic ratios (30 seeds) ==")
    for n in (6, 8, 9):
        ratios = {k: [] for k in ('nn', 'ins', '2opt', 'oropt', 'tsp')}
        for seed in range(30):
            d = random_euclidean_grid(n, seed)
            opt, _, _ = held_karp_latency(d)
            nn = nearest_neighbour(d)
            t2, _ = two_opt(d, nn)
            _, tt = held_karp_path(d)
            ratios['nn'].append(latency(d, nn) / opt)
            ratios['ins'].append(latency(d, cheapest_insertion(d)) / opt)
            ratios['2opt'].append(latency(d, t2) / opt)
            ratios['oropt'].append(latency(d, or_opt(d, t2)) / opt)
            ratios['tsp'].append(latency(d, tt) / opt)
        print(f"  n={n}:", {k: (round(float(mean(v)), 4),
                                  round(float(max(v)), 4))
                              for k, v in ratios.items()})


def table5_clusters():
    print("== 5. Two clusters 4+4, gap sweep (insertion penalty) ==")
    for gap in (2, 5, 10, 20, 50):
        d = two_clusters(4, 4, gap, spread=2, seed=1)
        opt, _, _ = held_karp_latency(d)
        print(f"  gap={gap}: opt {opt}, NN {latency(d, nearest_neighbour(d))}"
              f", insertion {latency(d, cheapest_insertion(d))}")
    interleave = 0
    for seed in range(30):
        d = two_clusters(4, 4, 10, spread=3, seed=seed)
        _, tour, _ = held_karp_latency(d)
        if set(tour[:4]) != {1, 2, 3, 4}:
            interleave += 1
    print(f"  optimal tour interleaves clusters: {interleave}/30 seeds")


def table6_line():
    print("== 6. Points on a line, NN vs optimal (seeded search) ==")
    rng = random.Random(0)
    found = tried = 0
    worst = (F(1), None)
    for _ in range(3000):
        pos = [rng.randint(-9, 9) for _ in range(7)]
        if 0 in pos or len(set(pos)) < 7:
            continue
        tried += 1
        d = line_instance(pos)
        opt, _ = brute_force(d)
        ratio = latency(d, nearest_neighbour(d)) / opt
        if ratio > 1:
            found += 1
            if ratio > worst[0]:
                worst = (ratio, pos)
    print(f"  NN suboptimal on line: {found}/{tried}, worst {worst[0]} "
          f"at positions {worst[1]}")


def table7_local_optima():
    print("== 7. 2-opt local optima and reaching the optimum ==")
    for n in (6, 7):
        counts = [len(local_optima(random_euclidean_grid(n, s)))
                  for s in range(20)]
        print(f"  n={n}: local optima mean {sum(counts)/len(counts)}, "
              f"max {max(counts)} (of {math.factorial(n)} tours)")
    reach = dict(nn_ms=0, twoopt_nn=0, oropt=0, twoopt_all=0)
    for seed in range(40):
        d = random_euclidean_grid(8, seed)
        opt, _, _ = held_karp_latency(d)
        cands = [nearest_neighbour(d, s) for s in range(1, 9)]
        if min(latency(d, c) for c in cands) == opt:
            reach['nn_ms'] += 1
        t2, _ = two_opt(d, nearest_neighbour(d))
        if latency(d, t2) == opt:
            reach['twoopt_nn'] += 1
        if latency(d, or_opt(d, t2)) == opt:
            reach['oropt'] += 1
        if min(latency(d, two_opt(d, c)[0]) for c in cands) == opt:
            reach['twoopt_all'] += 1
    print(f"  reach optimum /40 (n=8): {reach}")


def table8_bounds():
    print("== 8. Lower bounds: tightness and validity ==")
    for n in (6, 8):
        ratios = {k: [] for k in ('direct', 'arcs', 'mst')}
        for seed in range(30):
            d = random_euclidean_grid(n, seed)
            opt, _, _ = held_karp_latency(d)
            ratios['direct'].append(lb_direct(d) / opt)
            ratios['arcs'].append(lb_arcs(d) / opt)
            ratios['mst'].append(lb_mst_prefix(d) / opt)
        print(f"  grid n={n} mean LB/opt:",
              {k: round(float(mean(v)), 4) for k, v in ratios.items()})
    viol = 0
    for seed in range(200):
        d = random_matrix(6, seed, symmetric=True, metric=False)
        opt, _, _ = held_karp_latency(d)
        assert lb_arcs(d) <= opt and lb_mst_prefix(d) <= opt
        if lb_direct(d) > opt:
            viol += 1
    print(f"  non-metric: lb_direct exceeds optimum {viol}/200; "
          f"lb_arcs/lb_mst never do")


def table9_variants():
    print("== 9. Variants change the optimum (grid n=7, 50 seeds) ==")
    weighted = returned = 0
    for seed in range(50):
        d = random_euclidean_grid(7, seed)
        _, tours = brute_force(d)
        w = {i: F(1) for i in range(1, 8)}
        w[7] = F(10)
        best_w = min(latency(d, t, w)
                     for t in itertools.permutations(range(1, 8)))
        if min(latency(d, t, w) for t in tours) > best_w:
            weighted += 1
        obj = lambda d, t: latency(d, t) + d[t[-1]][0]
        best_r, _ = brute_force(d, obj)
        if min(obj(d, t) for t in tours) > best_r:
            returned += 1
    print(f"  priority weight x10 on one customer flips optimum: "
          f"{weighted}/50")
    print(f"  counting the return leg once flips optimum: {returned}/50")
    for n in (5, 8, 12):
        shares = []
        for seed in range(20):
            d = random_euclidean_grid(n, seed)
            opt, tour, _ = held_karp_latency(d)
            shares.append(n * d[0][tour[0]] / opt)
        print(f"  first leg share of optimal latency n={n}: "
              f"{float(mean(shares)):.3f}")


def table10_asymmetry():
    print("== 10. Asymmetric vs symmetric (n=7, 100 seeds) ==")
    for sym, met, label in [(True, True, 'symmetric metric'),
                            (False, False, 'asymmetric')]:
        diff = 0
        ratios = []
        for seed in range(100):
            d = random_matrix(7, seed, symmetric=sym, metric=met)
            opt, _, _ = held_karp_latency(d)
            _, tt = held_karp_path(d)
            if latency(d, tt) > opt:
                diff += 1
            ratios.append(latency(d, nearest_neighbour(d)) / opt)
        print(f"  {label}: TSP tour not latency-optimal {diff}/100, "
              f"NN mean {float(mean(ratios)):.3f} "
              f"max {float(max(ratios)):.3f}")


if __name__ == '__main__':
    start = time.time()
    for fn in (table1_solver, table2_census_binary, table3_census_ternary,
               table4_grid_scaling, table5_clusters, table6_line,
               table7_local_optima, table8_bounds, table9_variants,
               table10_asymmetry):
        fn()
    print(f"total {time.time() - start:.1f}s")

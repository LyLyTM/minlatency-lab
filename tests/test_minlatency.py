import itertools
import random
import unittest
from fractions import Fraction as F

from minlatency.core import (
    arrivals, brute_force, census_binary, cheapest_insertion,
    held_karp_latency, held_karp_path, is_metric, latency,
    latency_by_legs, lb_arcs, lb_direct, lb_mst_prefix, line_instance,
    local_optima, nearest_neighbour, or_opt, path_length,
    random_euclidean_grid, random_matrix, tour_length, two_clusters,
    two_opt,
)


class TestObjectives(unittest.TestCase):
    def test_leg_weight_identity(self):
        for seed in range(10):
            d = random_matrix(6, seed, symmetric=False)
            for tour in [(1, 2, 3, 4, 5, 6), (6, 3, 1, 5, 2, 4)]:
                self.assertEqual(latency(d, tour), latency_by_legs(d, tour))

    def test_arrivals_sum(self):
        d = line_instance([-2, 1, 3])
        self.assertEqual(arrivals(d, (2, 3, 1)), [F(1), F(3), F(8)])
        self.assertEqual(latency(d, (2, 3, 1)), F(12))

    def test_first_leg_weight_n(self):
        d = line_instance([5, 6, 7])
        # legs 5,1,1 with weights 3,2,1
        self.assertEqual(latency(d, (1, 2, 3)), F(3 * 5 + 2 + 1))

    def test_weighted_latency(self):
        d = line_instance([1, 10])
        w = {1: F(1), 2: F(10)}
        self.assertEqual(latency(d, (1, 2), w), F(1 + 100))
        self.assertEqual(latency(d, (2, 1), w), F(100 + 19))

    def test_tour_length_adds_return(self):
        d = line_instance([3, -4])
        self.assertEqual(path_length(d, (1, 2)), F(10))
        self.assertEqual(tour_length(d, (1, 2)), F(14))


class TestSolvers(unittest.TestCase):
    def test_held_karp_matches_brute_all_regimes(self):
        for seed in range(15):
            for sym, met in [(True, True), (True, False), (False, False)]:
                d = random_matrix(7, seed, symmetric=sym, metric=met)
                value, tour, _ = held_karp_latency(d)
                best, _ = brute_force(d)
                self.assertEqual(value, best)
                self.assertEqual(latency(d, tour), value)

    def test_held_karp_path_matches_brute(self):
        for seed in range(10):
            d = random_matrix(7, seed, symmetric=False)
            value, tour = held_karp_path(d)
            best, _ = brute_force(d, path_length)
            self.assertEqual(value, best)
            self.assertEqual(path_length(d, tour), value)

    def test_held_karp_state_count(self):
        d = random_euclidean_grid(8, 1)
        _, _, states = held_karp_latency(d)
        self.assertEqual(states, 8 * 2 ** 7)

    def test_single_customer(self):
        d = line_instance([7])
        self.assertEqual(held_karp_latency(d)[:2], (F(7), (1,)))


class TestCensus(unittest.TestCase):
    def test_binary_census_size_and_metric(self):
        mats = list(census_binary(4))
        self.assertEqual(len(mats), 1024)
        self.assertTrue(all(is_metric(d) for d in mats))

    def test_binary_census_tsp_optimal_is_latency_optimal(self):
        # With distances in {1,2} at n=4 some tour is always both
        # TSP-path-optimal and latency-optimal (full census).
        for d in census_binary(4):
            opt, _ = brute_force(d)
            _, tsp_tours = brute_force(d, path_length)
            self.assertEqual(min(latency(d, t) for t in tsp_tours), opt)

    def test_ternary_census_counterexample_exists(self):
        # Distances in {1,2,3} break it: explicit witness.
        pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
        vals = (1, 2, 3, 3, 2, 1, 1, 3, 3, 3)
        d = [[F(0)] * 5 for _ in range(5)]
        for v, (i, j) in zip(vals, pairs):
            d[i][j] = d[j][i] = F(v)
        opt, _ = brute_force(d)
        _, tsp_tours = brute_force(d, path_length)
        self.assertEqual(min(latency(d, t) for t in tsp_tours) / opt, F(5, 4))

    def test_tsp_mlp_disagreement_is_symmetric_event(self):
        # "No TSP-optimal tour is latency-optimal" and "no
        # latency-optimal tour is TSP-optimal" are the same event:
        # both say the two optimal sets are disjoint.
        for seed in range(30):
            d = random_euclidean_grid(7, seed)
            opt, mlp_tours = brute_force(d)
            tspv, tsp_tours = brute_force(d, path_length)
            a = min(latency(d, t) for t in tsp_tours) > opt
            b = min(path_length(d, t) for t in mlp_tours) > tspv
            self.assertEqual(a, b)


class TestHeuristics(unittest.TestCase):
    def test_nn_never_beats_optimum(self):
        for seed in range(20):
            d = random_euclidean_grid(8, seed)
            opt, _, _ = held_karp_latency(d)
            self.assertGreaterEqual(latency(d, nearest_neighbour(d)), opt)
            self.assertGreaterEqual(latency(d, cheapest_insertion(d)), opt)

    def test_two_opt_improves_or_keeps(self):
        for seed in range(20):
            d = random_matrix(8, seed, symmetric=False)
            nn = nearest_neighbour(d)
            t2, _ = two_opt(d, nn)
            self.assertLessEqual(latency(d, t2), latency(d, nn))
            self.assertLessEqual(latency(d, or_opt(d, t2)), latency(d, t2))

    def test_two_opt_result_is_local_optimum(self):
        d = random_euclidean_grid(7, 3)
        t2, _ = two_opt(d, nearest_neighbour(d))
        self.assertIn(t2, local_optima(d))

    def test_insertion_loses_on_far_cluster(self):
        # Cheapest insertion keeps trying to slot far customers early;
        # NN just finishes the near cluster first.
        d = two_clusters(4, 4, 50, spread=2, seed=1)
        opt, _, _ = held_karp_latency(d)
        self.assertEqual(latency(d, nearest_neighbour(d)), opt)
        self.assertGreater(latency(d, cheapest_insertion(d)), opt)

    def test_line_nn_counterexample(self):
        pos = [-4, 2, 8, -3, 6, -2, -5]
        d = line_instance(pos)
        opt, _ = brute_force(d)
        self.assertEqual(latency(d, nearest_neighbour(d)) / opt, F(47, 30))


class TestBounds(unittest.TestCase):
    def test_bounds_valid_on_metric(self):
        for seed in range(30):
            d = random_matrix(7, seed, symmetric=True, metric=True)
            opt, _, _ = held_karp_latency(d)
            self.assertLessEqual(lb_direct(d), opt)
            self.assertLessEqual(lb_arcs(d), opt)
            self.assertLessEqual(lb_mst_prefix(d), opt)

    def test_arcs_and_mst_bounds_valid_without_metric(self):
        for seed in range(50):
            d = random_matrix(6, seed, symmetric=False)
            opt, _, _ = held_karp_latency(d)
            self.assertLessEqual(lb_arcs(d), opt)
            self.assertLessEqual(lb_mst_prefix(d), opt)

    def test_direct_bound_can_fail_without_triangle_inequality(self):
        # One cheap depot arc, the rest expensive, hops cheap:
        # arrivals 1,2,3 beat the direct distances 1,10,10.
        d = [[F(0), F(1), F(10), F(10)],
             [F(1), F(0), F(1), F(1)],
             [F(10), F(1), F(0), F(1)],
             [F(10), F(1), F(1), F(0)]]
        opt, _, _ = held_karp_latency(d)
        self.assertEqual(opt, F(6))
        self.assertEqual(lb_direct(d), F(21))
        self.assertGreater(lb_direct(d), opt)


class TestVariants(unittest.TestCase):
    def test_reversal_changes_latency_not_path_symmetric(self):
        d = random_matrix(6, 3, symmetric=True, metric=True)
        t = (1, 2, 3, 4, 5, 6)
        # path lengths differ too (depot leg moves), latency more so
        self.assertNotEqual(latency(d, t), latency(d, t[::-1]))

    def test_priority_weight_can_flip_optimum(self):
        d = line_instance([-1, 1, 10])
        _, tours = brute_force(d)
        w = {1: F(1), 2: F(1), 3: F(10)}
        best_w = min(latency(d, t, w)
                     for t in itertools.permutations(range(1, 4)))
        self.assertLess(best_w, min(latency(d, t, w) for t in tours))

    def test_cluster_optimum_usually_near_first(self):
        interleave = 0
        for seed in range(30):
            d = two_clusters(4, 4, 10, spread=3, seed=seed)
            _, tour, _ = held_karp_latency(d)
            if set(tour[:4]) != {1, 2, 3, 4}:
                interleave += 1
        self.assertEqual(interleave, 2)


if __name__ == "__main__":
    unittest.main()

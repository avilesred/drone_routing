import itertools
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import exact_bb                                                           # noqa: E402
import geo_heuristic                                                      # noqa: E402
import metaheuristic                                                      # noqa: E402
from common.decode import pareto_decode                                   # noqa: E402
from common.instance import instance_from_dict                            # noqa: E402
from common.pareto import dominates, hypervolume_3d, nondominated_indices  # noqa: E402
from common.solution import evaluate, validate_solution                   # noqa: E402
from scripts.generate_instances import generate                           # noqa: E402


def brute_force_front(inst):
    """Oráculo: enumera todas las permutaciones y todas las elecciones de tramo."""
    pts = set()
    for perm in itertools.permutations(range(1, inst.N + 1)):
        seq = [0] + list(perm) + [0]
        choices = [list(inst.leg_map[seq[i]][seq[i + 1]].keys()) for i in range(inst.N + 1)]
        if any(not c for c in choices):
            continue
        for stops in itertools.product(*choices):
            obj = evaluate(inst, perm, stops)
            if obj is not None:
                pts.add((round(obj[0], 6), round(obj[1], 6), obj[2]))
    pts = sorted(pts)
    return [pts[i] for i in nondominated_indices(pts)]


class TestAlgorithms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inst = instance_from_dict(generate(5, 3, 3, seed=5, name="tiny"))
        cls.oracle = brute_force_front(cls.inst)
        assert cls.oracle, "el oráculo debe encontrar al menos una solución factible"

    def _vectors(self, sols):
        return sorted((round(s.obj[0], 6), round(s.obj[1], 6), s.obj[2]) for s in sols)

    def test_exact_matches_bruteforce(self):
        res = exact_bb.solve(self.inst, time_limit=60)
        self.assertTrue(res.optimal)
        self.assertEqual(self._vectors(res.solutions), sorted(self.oracle))

    def test_exact_without_warm_start_matches(self):
        res = exact_bb.solve(self.inst, time_limit=60, warm_start=False)
        self.assertEqual(self._vectors(res.solutions), sorted(self.oracle))

    def test_pareto_decode_union_matches_bruteforce(self):
        sols = []
        for perm in itertools.permutations(range(1, self.inst.N + 1)):
            sols.extend(pareto_decode(self.inst, perm))
        pts = [(round(s.obj[0], 6), round(s.obj[1], 6), s.obj[2]) for s in sols]
        front = sorted(set(pts[i] for i in nondominated_indices(pts)))
        self.assertEqual(front, sorted(self.oracle))

    def test_all_solutions_valid_and_never_beat_exact(self):
        exact = exact_bb.solve(self.inst, time_limit=60)
        for algo in (geo_heuristic.solve(self.inst), metaheuristic.solve(self.inst, seed=1, generations=60)):
            self.assertTrue(algo.solutions)
            for s in algo.solutions:
                self.assertEqual(validate_solution(self.inst, s), [])
                self.assertFalse(any(dominates(s.obj, e.obj) for e in exact.solutions))

    def test_validator_detects_errors(self):
        res = exact_bb.solve(self.inst, time_limit=60)
        s = res.solutions[0]
        bad = type(s)(s.perm[:-1] + (s.perm[0],), s.stops, s.obj)       # destino repetido
        self.assertTrue(validate_solution(self.inst, bad))

    def test_hypervolume_known_value(self):
        import numpy as np
        self.assertAlmostEqual(hypervolume_3d(np.array([[0.0, 0.0, 0.0]]), (1, 1, 1)), 1.0)
        pts = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5]])      # 0.25 + 0.25 - 0.125 de solape
        self.assertAlmostEqual(hypervolume_3d(pts, (1, 1, 1)), 0.375, places=6)


if __name__ == "__main__":
    unittest.main()

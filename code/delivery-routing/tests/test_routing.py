"""Offline tests: the data, the baselines, the rules and the circuit."""

import sys
import tempfile
import unittest
from itertools import permutations
from pathlib import Path

import numpy as np
from qiskit.quantum_info import Statevector

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from routing.benchmark import benchmark, load_config  # noqa: E402
from routing.classical import exact, local_search, neighbours  # noqa: E402
from routing.data import make_round  # noqa: E402
from routing.qaoa import build_circuit, probabilities, sample_circuit  # noqa: E402
from routing.quantum import constrained_arm, penalty_arm  # noqa: E402

ANGLES = [0.4, 0.9, -0.6, -0.2]


class DataTests(unittest.TestCase):
    def test_same_seed_same_area(self):
        np.testing.assert_array_equal(make_round(4, 1).minutes, make_round(4, 1).minutes)
        self.assertFalse(np.allclose(make_round(4, 1).minutes, make_round(4, 2).minutes))

    def test_cost_adds_the_legs(self):
        problem = make_round(3, 0)
        m = problem.minutes
        self.assertAlmostEqual(float(problem.cost([2, 0, 1])), m[0, 3] + m[3, 1] + m[1, 2] + m[2, 0])

    def test_too_few_stops_are_rejected(self):
        with self.assertRaises(ValueError):
            make_round(2, 0)


class ClassicalTests(unittest.TestCase):
    def test_exact_agrees_with_a_plain_loop(self):
        problem = make_round(5, 3)
        order, minutes, count = exact(problem)
        plain = {o: float(problem.cost(o)) for o in permutations(range(5))}
        self.assertEqual(order, min(plain, key=plain.get))
        self.assertAlmostEqual(minutes, min(plain.values()))
        self.assertEqual(count, 120)

    def test_local_search_is_valid_and_not_better_than_exact(self):
        for seed in range(5):
            problem = make_round(6, seed)
            order, minutes, _ = local_search(problem)
            self.assertEqual(sorted(order), list(range(6)))
            self.assertAlmostEqual(minutes, float(problem.cost(order)))
            self.assertGreaterEqual(minutes, exact(problem)[1] - 1e-9)

    def test_neighbours_are_other_valid_orders(self):
        found = neighbours([0, 1, 2, 3])
        self.assertNotIn((0, 1, 2, 3), found)
        self.assertTrue(all(sorted(order) == [0, 1, 2, 3] for order in found))


class QuantumTests(unittest.TestCase):
    def setUp(self):
        self.problem = make_round(3, 1)
        self.arms = [constrained_arm(self.problem, 1.0), penalty_arm(self.problem, 1.0)]

    def test_number_of_valid_rounds(self):
        self.assertEqual([int(arm.feasible.sum()) for arm in self.arms], [6, 6])
        self.assertEqual(int(constrained_arm(make_round(5, 0), 1.0).feasible.sum()), 120)

    def test_energy_equals_minutes_on_valid_rounds(self):
        for arm in self.arms:
            np.testing.assert_allclose(arm.energies[arm.feasible], arm.costs[arm.feasible], atol=1e-9)

    def test_breaking_a_rule_costs_the_penalty(self):
        arm = constrained_arm(self.problem, 1.0)
        bits = np.zeros(9, dtype=int)
        bits[[0, 3, 7]] = 1  # stop 0 twice, stop 1 once, stop 2 never
        m = self.problem.minutes
        row = int(np.flatnonzero((arm.bits == bits).all(axis=1))[0])
        self.assertFalse(arm.feasible[row])
        self.assertAlmostEqual(arm.energies[row], m[0, 1] + m[1, 2] + m[2, 0] + 2 * m.max())

    def test_qiskit_circuit_matches_the_numpy_simulation(self):
        for arm in self.arms:
            full = Statevector(build_circuit(arm, ANGLES)).probabilities()
            inside = full[arm.bits.astype(np.int64) @ (1 << np.arange(arm.qubits))]
            np.testing.assert_allclose(inside, probabilities(arm, ANGLES), atol=1e-9)
            self.assertAlmostEqual(inside.sum(), 1, places=9)

    def test_every_constrained_sample_has_one_stop_per_position(self):
        counts = sample_circuit(build_circuit(self.arms[0], ANGLES), 500, 0)
        for state in counts:
            for position in range(3):
                self.assertEqual(bin((state >> 3 * position) & 7).count("1"), 1)


class BenchmarkTests(unittest.TestCase):
    def test_small_benchmark_writes_its_files(self):
        config = {**load_config(), "stops": [3], "seeds": [0], "layers": 1, "restarts": 1, "maxiter": 10,
                  "tuning_seeds": [100], "tuning_stops": 3, "tuning_layers": 1}
        with tempfile.TemporaryDirectory() as folder:
            table = benchmark(config, Path(folder), log=lambda text: None)
            names = {path.name for path in Path(folder).iterdir()}
        self.assertEqual(names, {"results.csv", "tuning.csv", "gates.csv", "summary.md"})
        self.assertIn("QAOA, position rule kept", table)

    def test_readme_table_is_the_measured_one(self):
        summary = (PROJECT / "results" / "summary.md").read_text(encoding="utf-8").strip()
        self.assertIn(summary, (PROJECT / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
